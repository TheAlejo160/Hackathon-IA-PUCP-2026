"""Reentrena el selector de viento y el sesgo térmico de Cordillera v11."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from app.modelo import ROOT, ventanas
from app.modelo_hibrido import ModeloHibrido, atributos_expertos, corregir_viento_v
from train.calibrar_residuos import CORTES, cargar
from train.estructuras_aprendizaje import HistorialEnlazado
from train.entrenar import exportar_csv
from train.mejorar import metricas
from train.probar_moe import VENTANAS, ajustar_arbol, obtener_mapas
from train.sectorizar import FIN_OFICIAL

CORTE_ADICIONAL = "2024062300"


def calibrar(historia):
    atributos, diferencias, errores, _, _ = zip(*historia)
    arbol = ajustar_arbol(np.concatenate(atributos), np.concatenate(diferencias) / 2,
                          np.concatenate(errores) / 2, .1, .015)
    sumas = np.sum([bloque[3] for bloque in historia], axis=0, dtype=np.float64)
    cantidad = sum(bloque[4] for bloque in historia)
    sesgo_t = (.125 * sumas / cantidad).astype(np.float32)
    return dict(v11_regla_v=arbol.serializar(), v11_sesgo_t=sesgo_t)


def resumir(atributos, diferencia_v, error, puntos):
    return (atributos[:, puntos].reshape(-1, 5), diferencia_v.reshape(-1, 3),
            error[:, puntos, 3].ravel(), error[..., 1].sum(0, dtype=np.float64), len(error))


def medir(base, expertos, f, y, clima, h, control, estado):
    pred = base.copy()
    pred[..., 1] += estado["v11_sesgo_t"]
    pred[..., 3] += corregir_viento_v(base[..., 3], expertos[..., 3, :], f, estado["v11_regla_v"])
    fase = h % 3 == 0
    for nombre, m in (("horario CSV", fase), ("control", fase & control), ("todas las horas", slice(None))):
        if isinstance(m, np.ndarray) and not m.any():
            continue
        score_base, rmse_base = metricas(base[m], y[m], clima[m])
        score, rmse = metricas(pred[m], y[m], clima[m])
        yield dict(tramo=nombre, v10=score_base, v11=score, delta=score - score_base,
                   rmse_v10=rmse_base, rmse_v11=rmse)


def validar(datos, cache, extra):
    g, _, _, t, _, x, h, y = cargar(datos)
    cache.mkdir(parents=True, exist_ok=True)
    historia = HistorialEnlazado()
    resultados = []
    rng = np.random.default_rng(431)
    cortes = VENTANAS + (CORTE_ADICIONAL,) if extra else VENTANAS
    parcial = None
    for corte in cortes:
        especial = corte == CORTE_ADICIONAL
        fin = FIN_OFICIAL if especial else CORTES[CORTES.index(corte) + 1]
        idx = np.flatnonzero((t >= corte) & (t < fin))
        base, expertos = obtener_mapas(datos, cache, corte, fin if especial else None)
        f = atributos_expertos(g, x[idx], h[idx])
        objetivos = y[idx]
        if len(historia) >= 2:
            ent = t < corte
            clima = np.stack([y[ent & (h == hora)].mean(0) for hora in range(24)])[h[idx]]
            control = (t[idx] >= f"{corte[:6]}2300") & (not especial)
            datos_historia = historia.snapshot()
            if especial:
                datos_historia = (*datos_historia[:-1], parcial)
            estado = calibrar(datos_historia)
            for fila in medir(base, expertos, f, objetivos, clima, h[idx], control, estado):
                resultados.append(dict(corte=corte, adicional=especial, **fila))
                print(f"{corte} | {fila['tramo']} | delta {fila['delta']:+.8f}", flush=True)
        if especial:
            break
        puntos = rng.choice(g.dem.size, 40, replace=False)
        e = objetivos - base
        dv = expertos[:, puntos, 3] - base[:, puntos, 3, None]
        historia.append(resumir(f, dv, e, puntos))
        if extra and corte == VENTANAS[-1]:
            # El selector del corte adicional solo ve el tramo ocurrido antes del 23.
            anterior = t[idx] < CORTE_ADICIONAL
            parcial = resumir(f[anterior], dv[anterior], e[anterior], puntos)
    return resultados, calibrar(historia.snapshot())


def ejecutar(datos, cache, destino, base, extra, solo_validar):
    destino.mkdir(parents=True, exist_ok=True)
    resultados, correccion = validar(datos, cache, extra)
    (destino / "validacion.json").write_text(json.dumps(resultados, indent=2), encoding="utf-8")
    if solo_validar:
        return
    if not extra or any(m["delta"] <= 0 for m in resultados):
        raise ValueError("La exportación requiere ganar todos los tramos, incluido el corte del 23 de junio.")
    with np.load(base, allow_pickle=False) as f:
        estado = dict(f)
    g, _, _, t, _, _, _, _ = cargar(datos)
    if len(estado["reg_referencias"]) != len(t) or max(t) >= FIN_OFICIAL:
        raise ValueError("La base debe ser v10 entrenada con todas las horas oficiales.")
    estado.update(correccion)
    modelo = ModeloHibrido(g, estado, "numpy")
    with np.load(datos / "test.npz", allow_pickle=False) as f:
        tiempos = f["times"]
        if min(tiempos) <= max(t):
            raise ValueError("Se solapan entrenamiento y prueba.")
        pred = modelo.predecir(ventanas(f["X"], tiempos), tiempos)
    pesos, csv = destino / "cordillera_v11.npz", destino / "submission_v11.csv"
    np.savez_compressed(pesos, **estado)
    exportar_csv(datos, csv, pred, tiempos, g.forma)
    for ruta in (pesos, csv):
        print(f"{ruta.name} | SHA-256 {hashlib.sha256(ruta.read_bytes()).hexdigest()}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datos", type=Path, default=ROOT / "data")
    p.add_argument("--cache", type=Path, default=ROOT / "salidas" / "experimentos_moe")
    p.add_argument("--destino", type=Path, default=ROOT / "salidas" / "candidato_v11")
    p.add_argument("--base", type=Path, default=ROOT / "models" / "cordillera_v10.npz")
    p.add_argument("--solo-validar", action="store_true")
    p.add_argument("--sin-corte-adicional", action="store_true", help="omite el reentrenamiento del 23 de junio")
    args = p.parse_args()
    ejecutar(args.datos, args.cache, args.destino, args.base, not args.sin_corte_adicional, args.solo_validar)
