"""Evalúa una corrección causal de expertos sobre las predicciones fuera de muestra de v14."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from app.modelo import ROOT
from app.modelo_hibrido import atributos_expertos
from train.afinar_viento import CORTE_ADICIONAL
from train.entrenar_v14 import (
    PESO_V14_M1,
    PESO_V14_U2,
    PESO_V14_U3,
    PESO_V14_U4,
    PESO_V14_U5,
)
from train.estructuras_aprendizaje import HistorialEnlazado
from train.experimento_v13 import diagnosticar_extremos
from train.experimento_v14 import cargar_bloques_hasta_v13
from train.mejorar import metricas
from train.probar_moe import ajustar_arbol

ESCALAS = np.array([10.0, 1.0, 2.0, 2.0], dtype=np.float32)
LIMITE_PESO = 0.10
PENALIZACION = 0.015
MIN_TRAMOS = 12
PUNTOS_POR_CORTE = 40


def validar_pesos_v14(estado):
    esperados = {
        "v14_peso_u2": PESO_V14_U2,
        "v14_peso_u3": PESO_V14_U3,
        "v14_peso_u4": PESO_V14_U4,
        "v14_peso_u5": PESO_V14_U5,
        "v14_peso_m1": PESO_V14_M1,
    }
    for clave, peso in esperados.items():
        if clave not in estado or not np.array_equal(estado[clave], peso):
            raise ValueError(f"El checkpoint no usa el ensamble V14 esperado: {clave}")


def caracteristicas_v15(g, x, h, v14):
    base = atributos_expertos(g, x, h)
    rapidez = np.hypot(v14[..., 2], v14[..., 3])
    extras = np.stack((v14[..., 0], rapidez), axis=-1)
    return np.concatenate((base, extras), axis=-1).astype(np.float32)


def prediccion_v14(bloque, cache_v14):
    sufijo = f"{bloque['corte']}-adicional" if bloque["adicional"] else bloque["corte"]
    with np.load(cache_v14 / f"m1-analog-{sufijo}.npz", allow_pickle=False) as f:
        m1 = f["pred"]
    with np.load(cache_v14 / f"unet-U5_geo-{sufijo}.npz", allow_pickle=False) as f:
        u5 = f["pred"]

    v11 = bloque["v11"]
    ramas = (bloque["u2"], bloque["u3"], bloque["u4"], u5, m1)
    pesos = (PESO_V14_U2, PESO_V14_U3, PESO_V14_U4, PESO_V14_U5, PESO_V14_M1)
    pred = v11.copy()
    for rama, peso in zip(ramas, pesos):
        pred += peso * (rama - v11)
    pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
    deltas = np.stack(ramas, axis=-1) - pred[..., None]
    return pred, deltas


def resumir_bloque(caracteristicas, deltas, error, puntos, mascara):
    if not mascara.any():
        return None
    f = caracteristicas[mascara][:, puntos].reshape(-1, caracteristicas.shape[-1])
    d = deltas[mascara][:, puntos].reshape(-1, 4, deltas.shape[-1])
    e = error[mascara][:, puntos].reshape(-1, 4)
    return f.astype(np.float32), d.astype(np.float32), e.astype(np.float32)


def ajustar_expertos(historia):
    registros = historia.snapshot() if isinstance(historia, HistorialEnlazado) else tuple(historia)
    if not registros:
        raise ValueError("Se necesitan registros causales previos para ajustar V15.")
    f_hist, d_hist, e_hist = (np.concatenate(partes, axis=0) for partes in zip(*registros))
    arboles = []
    for canal, escala in enumerate(ESCALAS):
        arboles.append(
            ajustar_arbol(
                f_hist,
                d_hist[:, canal, :] / escala,
                e_hist[:, canal] / escala,
                LIMITE_PESO,
                PENALIZACION,
            )
        )
    return arboles


def aplicar_expertos(pred_v14, caracteristicas, deltas, arboles):
    corregida = pred_v14.copy()
    for canal, arbol in enumerate(arboles):
        corregida[..., canal] += arbol.aplicar(caracteristicas, deltas[..., canal, :])
    corregida[..., 0] = np.clip(corregida[..., 0], 0.0, 100.0)
    return corregida


def evaluar_tramos(bloque, pred_v14, pred_v15):
    fase = bloque["horas"] % 3 == 0
    mascaras = (
        ("horario CSV", fase),
        ("control", fase & bloque["control"]),
        ("todas las horas", np.ones(len(fase), dtype=bool)),
    )
    filas = []
    for nombre, mascara in mascaras:
        if not mascara.any():
            continue
        score14, rmse14 = metricas(pred_v14[mascara], bloque["y"][mascara], bloque["clima"][mascara])
        score15, rmse15 = metricas(pred_v15[mascara], bloque["y"][mascara], bloque["clima"][mascara])
        filas.append({
            "corte": bloque["corte"],
            "adicional": bloque["adicional"],
            "tramo": nombre,
            "v14": score14,
            "v15": score15,
            "delta": score15 - score14,
            "rmse_v14": rmse14,
            "rmse_v15": rmse15,
            "extremos_v14": diagnosticar_extremos(pred_v14[mascara], bloque["y"][mascara]),
            "extremos_v15": diagnosticar_extremos(pred_v15[mascara], bloque["y"][mascara]),
        })
    return filas


def aprobado(filas):
    claves = {(fila["corte"], fila["tramo"]) for fila in filas}
    adicionales = {fila["tramo"] for fila in filas if fila["adicional"]}
    return (
        len(filas) == len(claves) == MIN_TRAMOS
        and adicionales == {"horario CSV", "todas las horas"}
        and all(fila["adicional"] == (fila["corte"] == CORTE_ADICIONAL) for fila in filas)
        and all(np.isfinite(fila["delta"]) and fila["delta"] >= 0 for fila in filas)
        and any(fila["delta"] > 0 for fila in filas)
    )


def ejecutar(datos, cache_v12, cache_v13, cache_v14, base_v14, destino, incluir_adicional):
    destino.mkdir(parents=True, exist_ok=True)
    ruta_resultados = destino / "resultados_v15.json"
    ruta_estado = destino / "estado_v15.npz"
    if ruta_resultados.exists() or ruta_estado.exists():
        raise FileExistsError(f"El destino ya contiene resultados V15: {destino}")

    digest = hashlib.sha256()
    with base_v14.open("rb") as archivo:
        for bloque_archivo in iter(lambda: archivo.read(1024 * 1024), b""):
            digest.update(bloque_archivo)
    sha_v14 = digest.hexdigest()
    with np.load(base_v14, allow_pickle=False) as f:
        validar_pesos_v14(dict(f))
    g, _, t_all, x_all, h_all, y_all, bloques = cargar_bloques_hasta_v13(
        datos, cache_v12, cache_v13, incluir_adicional
    )
    cache_v14.mkdir(parents=True, exist_ok=True)
    historial = HistorialEnlazado()
    rng = np.random.default_rng(1501)
    puntos = rng.choice(g.dem.size, PUNTOS_POR_CORTE, replace=False)
    parcial = None
    filas = []

    for bloque in bloques:
        if not bloque["evaluar"]:
            continue
        pred14, deltas = prediccion_v14(bloque, cache_v14)
        rasgos = caracteristicas_v15(g, x_all[bloque["idx"]], h_all[bloque["idx"]], pred14)
        error = bloque["y"] - pred14

        historia_ajuste = historial.snapshot()
        if bloque["adicional"]:
            if parcial is None:
                raise ValueError("Falta el historial anterior al corte adicional de V15.")
            historia_ajuste = (*historia_ajuste[:-1], parcial)
        if historia_ajuste:
            arboles = ajustar_expertos(historia_ajuste)
            pred15 = aplicar_expertos(pred14, rasgos, deltas, arboles)
        else:
            pred15 = pred14.copy()
        nuevas_filas = evaluar_tramos(bloque, pred14, pred15)
        filas.extend(nuevas_filas)
        horario = next(f["delta"] for f in nuevas_filas if f["tramo"] == "horario CSV")
        print(f"{bloque['corte']} | delta horario CSV {horario:+.7f}", flush=True)

        if not bloque["adicional"]:
            resumen = resumir_bloque(
                rasgos, deltas, error, puntos, np.ones(len(bloque["idx"]), dtype=bool)
            )
            if resumen is not None:
                historial.append(resumen)
            if incluir_adicional and bloque["corte"] == "2024061600":
                fechas = t_all[bloque["idx"]]
                mascara_previa = fechas < CORTE_ADICIONAL
                parcial = resumir_bloque(rasgos, deltas, error, puntos, mascara_previa)

    arboles_finales = ajustar_expertos(historial)
    principales = [fila for fila in filas if not fila["adicional"]]
    adicionales = [fila for fila in filas if fila["adicional"]]
    resumen = {
        "tramos_evaluados": len(filas),
        "tramos_principales": len(principales),
        "tramos_adicionales": len(adicionales),
        "tramos_ganados": sum(fila["delta"] > 0 for fila in filas),
        "delta_minimo": round(float(min(fila["delta"] for fila in filas)), 8) if filas else None,
        "delta_medio": (
            round(float(np.mean([fila["delta"] for fila in filas])), 8) if filas else None
        ),
        "aceptado": aprobado(filas),
    }
    resultado = {
        "base_v14_sha256": sha_v14,
        "causal": True,
        "configuracion": {
            "peso_maximo": LIMITE_PESO,
            "penalizacion": PENALIZACION,
            "puntos_por_corte": PUNTOS_POR_CORTE,
            "tramos_minimos": MIN_TRAMOS,
        },
        "resumen": resumen,
        "detalle": filas,
    }
    ruta_resultados.write_text(json.dumps(resultado, indent=2), encoding="utf-8")
    if resumen["aceptado"]:
        np.savez_compressed(
            ruta_estado,
            arboles=np.stack([arbol.serializar() for arbol in arboles_finales]),
            base_v14_sha256=np.array(sha_v14),
            caracteristicas_version=np.int32(1),
        )
        print(f"V15 aceptado: {resumen} | estado={ruta_estado}", flush=True)
    else:
        print(f"V15 descartado; no se exporta estado ni CSV: {resumen}", flush=True)
    print(f"Resultados guardados en {ruta_resultados}", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=ROOT / "data")
    parser.add_argument("--cache-v12", type=Path, default=ROOT / "salidas" / "experimentos_v12_mps" / "cache")
    parser.add_argument("--cache-v13", type=Path, default=ROOT / "salidas" / "experimentos_v13_mps" / "cache")
    parser.add_argument("--cache-v14", type=Path, default=ROOT / "salidas" / "experimentos_v14_mps" / "cache")
    parser.add_argument("--base-v14", type=Path, default=ROOT / "salidas" / "candidato_v14_mps" / "cordillera_v14.npz")
    parser.add_argument("--destino", type=Path, default=ROOT / "salidas" / "experimentos_v15_mps")
    parser.add_argument("--sin-adicional", action="store_false", dest="incluir_adicional")
    parser.set_defaults(incluir_adicional=True)
    args = parser.parse_args()
    ejecutar(
        args.datos, args.cache_v12, args.cache_v13, args.cache_v14,
        args.base_v14, args.destino, args.incluir_adicional,
    )
