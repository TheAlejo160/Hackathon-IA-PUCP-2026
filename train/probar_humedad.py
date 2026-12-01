"""Mide calibración de humedad y recuperación de residuos sin usar el test."""
import argparse
import json
from pathlib import Path

import numpy as np

from app.modelo import ROOT
from app.modelo_hibrido import interpolar_gfs, rasgos_regionales
from train.calibrar_residuos import CORTES, cargar
from train.probar_moe import VENTANAS, obtener_mapas


def rasgos(grilla, x, h, base):
    gfs = interpolar_gfs(grilla, x)
    rh = base[..., 0]
    diferencia = (gfs[..., 0] - rh) / 20
    altitud = (grilla.dem.ravel() - 3400) / 1500
    temperatura = (base[..., 1] - 280) / 8
    ciclo = h.astype(np.float32)[:, None] * np.float32(np.pi / 12)
    rh_centrada = (rh - 65) / 20
    deficit = (1 - rh / 100) * np.exp(np.clip(.07 * (base[..., 1] - 273.15), -4, 4))
    componentes = np.broadcast_arrays(
        np.ones_like(rh), rh_centrada, np.maximum(rh - 75, 0) / 20, np.maximum(45 - rh, 0) / 20,
        diferencia, altitud, temperatura, (gfs[..., 1] - base[..., 1]) / 8,
        np.hypot(gfs[..., 2], gfs[..., 3]) / 4, np.sin(ciclo), np.cos(ciclo), deficit,
        rh_centrada * altitud, rh_centrada * diferencia, diferencia * temperatura,
    )
    return np.stack(componentes, axis=-1).astype(np.float32)


def calibraciones(historia, rasgos_actuales):
    for sesgo_extremos in (0., .15, .4, 1.):
        for ultimos in (None, 2):
            bloques = historia[-ultimos:] if ultimos else historia
            f, wrf, base = map(np.concatenate, zip(*bloques))
            pesos = 1 + sesgo_extremos * ((wrf >= 90) | (wrf < 30))
            ponderado = f * pesos[:, None]
            matriz, objetivo = ponderado.T @ f, ponderado.T @ (wrf - base)
            for ancho in (4, 12, 15):
                for penalizacion in (.03, .2, 1.):
                    regularizador = np.eye(ancho) * penalizacion * len(f)
                    beta = np.linalg.solve(matriz[:ancho, :ancho] + regularizador, objetivo[:ancho])
                    correccion = (rasgos_actuales[..., :ancho] @ beta.astype(np.float32)).clip(-10, 10)
                    for peso in (.25, .5, 1.):
                        yield dict(rasgos=ancho, sesgo_extremos=sesgo_extremos, ultimos=ultimos,
                                   penalizacion=penalizacion, peso=peso), correccion * peso


def analogos(historia, regional, h, idx, base):
    anteriores, error, seco, saturado = map(np.concatenate, zip(*historia))
    fase = 1 - np.cos((h[idx, None] - h[None, anteriores]) * np.pi / 12)
    for campos in ((0, 1, 4), (0, 1, 2, 3, 4, 5)):
        columnas = [i + j for j in (0, 6, 12) for i in campos]
        ref = regional[anteriores][:, columnas]
        actual = regional[idx][:, columnas]
        normal = (actual[:, None] - ref[None, :]) / ref.std(0).clip(.01)
        distancia = (normal ** 2).mean(-1)
        for hora in (.25, 1.):
            metrica = distancia + hora * fase
            for k in (24, 72):
                vecinos = np.argpartition(metrica, k, axis=1)[:, :k]
                w = np.exp(-2 * np.take_along_axis(metrica, vecinos, 1), dtype=np.float32)
                w /= w.sum(1, keepdims=True)
                matriz = np.zeros_like(metrica, dtype=np.float32)
                np.put_along_axis(matriz, vecinos, w, axis=1)
                correccion = matriz @ error
                amplitud = ((base - 72) / 25).clip(0, 1) - ((41 - base) / 25).clip(0, 1)
                extremo = .5 * amplitud * (matriz @ (seco + saturado))
                for reforzar in (False, True):
                    salida = correccion + extremo if reforzar else correccion
                    for peso in (.15, .4, .8):
                        yield dict(campos=len(campos), hora=hora, vecinos=k, extremos=reforzar, peso=peso), salida * peso


def evaluar(datos, cache):
    g, _, _, t, _, x, h, y = cargar(datos)
    cache.mkdir(parents=True, exist_ok=True)
    historia, vecinos, resultados = [], [], []
    regional = rasgos_regionales(x).mean((2, 3)).reshape(len(x), -1)
    for corte in VENTANAS:
        fin = CORTES[CORTES.index(corte) + 1]
        idx = np.flatnonzero((t >= corte) & (t < fin))
        base, _ = obtener_mapas(datos, cache, corte)
        actual = base[..., 0]
        verdad = y[idx, :, 0]
        error = verdad - actual
        f = rasgos(g, x[idx], h[idx], base)
        if len(historia) >= 2:
            fase = h[idx] % 3 == 0
            tramos = (("horario CSV", fase), ("control", fase & (t[idx] >= corte[:6] + "2300")),
                      ("todas las horas", np.ones(len(idx), dtype=bool)))
            referencias = [(nombre, m, verdad[m] >= 90, np.sqrt(np.mean(error[m] ** 2)))
                           for nombre, m in tramos if m.any()]
            variantes = (("regresión", calibraciones(historia, f)),
                         ("análogos", analogos(vecinos, regional, h, idx, actual)))
            for familia, candidatos in variantes:
                for perfil, ajuste in candidatos:
                    residual = (actual + ajuste).clip(0, 100) - verdad
                    for nombre, m, saturado, referencia in referencias:
                        rmse = float(np.sqrt(np.mean(residual[m] ** 2)))
                        resultados.append(dict(corte=corte, tramo=nombre, familia=familia, perfil=perfil,
                                               rmse=rmse, mejora_rmse=float(referencia) - rmse,
                                               sesgo_saturado=float(residual[m][saturado].mean())))
        historia.append((f[::2, ::5].reshape(-1, f.shape[-1]), verdad[::2, ::5].ravel(),
                         actual[::2, ::5].ravel()))
        positivo = np.maximum(error, 0)
        vecinos.append((idx, error, positivo * (verdad < 30), positivo * (verdad >= 90)))
    return resultados


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=ROOT / "data")
    parser.add_argument("--cache", type=Path, default=ROOT / "salidas" / "experimentos_moe")
    parser.add_argument("--salida", type=Path, default=ROOT / "salidas" / "pruebas_v12" / "humedad_reproducible.json")
    opciones = parser.parse_args()
    resultados = evaluar(opciones.datos, opciones.cache)
    opciones.salida.parent.mkdir(parents=True, exist_ok=True)
    opciones.salida.write_text(json.dumps(resultados, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{len(resultados)} comparaciones temporales en {opciones.salida}")
