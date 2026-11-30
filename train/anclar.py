"""Entrena Cordillera v8 sobre las diferencias entre GFS y WRF."""
import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np

from app.modelo import ROOT, ventanas
from app.modelo_hibrido import ModeloHibrido, interpolar_gfs
from train.calibrar_residuos import (CORTES, CORTES_VALIDACION, ajustar_corrector, cargar,
                                     entrenar as entrenar_v7, estado_regional, fecha, pronosticos_causales)
from train.cnn_regional import ajustar_cnn
from train.entrenar import exportar_csv
from train.mejorar import metricas
from train.sectorizar import FIN_OFICIAL

PESO_ANCLA = np.array([.2, .4, .2, .2], dtype=np.float32)
VENTANAS_VALIDACION = (CORTES_VALIDACION[0], "2024050100", CORTES_VALIDACION[1],
                       "2024060100", CORTES_VALIDACION[2])


def ajuste_anclado(g, lat, lon, x, h, y, ent, dias, base):
    gfs = interpolar_gfs(g, x[ent])
    clima_gfs = np.stack([gfs[h[ent] == i].mean(0) for i in range(24)])
    desajuste = y.copy()
    desajuste[ent] -= gfs - clima_gfs[h[ent]]
    estado = estado_regional(g, lat, lon, x, h, desajuste, ent, dias)
    for clave in ("reg_pca", "reg_referencias", "zona_proyecciones", "zona_escalas", "zona_mezcla"):
        if not np.array_equal(estado[clave], base[clave]):
            raise ValueError(f"El ajuste anclado cambió el espacio de entrada compartido: {clave}")
    return {
        "ancla_clima_gfs": clima_gfs,
        "ancla_clima": estado["reg_clima"],
        "ancla_esc_error": estado["reg_esc_error"],
        "ancla_base": estado["reg_base"],
        "ancla_coeficientes": estado["zona_coeficientes"],
        "ancla_peso": PESO_ANCLA,
    }


def dias_antes(tiempos, corte):
    return ((np.array([fecha(s) for s in tiempos]) - fecha(corte)) / np.timedelta64(1, "D")).astype(np.float32)


def preparar_validacion(datos, corte):
    g, lat, lon, t, gfs, x, h, y = cargar(datos)
    ent = np.flatnonzero(t < corte)
    dias = dias_antes(t[ent], corte)
    clima = np.stack([y[ent[h[ent] == i]].mean(0) for i in range(24)])
    corr, indices = pronosticos_causales(g, lat, lon, t, x, h, y, corte)
    base = ajustar_corrector(g, x, h, y, corr, indices)
    base.update(estado_regional(g, lat, lon, x, h, y, ent, dias))
    base.update({f"cnn_{k}": a for k, a in ajustar_cnn(g, x, gfs, h, y, ent, dias, clima).items()})
    ancla = ajuste_anclado(g, lat, lon, x, h, y, ent, dias, base)
    return g, t, x, h, y, ent, dias, clima, base, ancla


def validar(datos, corte):
    g, t, x, h, y, _, _, clima, base, ancla = preparar_validacion(datos, corte)
    fin = CORTES[CORTES.index(corte) + 1]
    val = np.flatnonzero((t >= corte) & (t < fin))
    for version, estado in (("v7", base), ("v8", base | ancla)):
        pred = ModeloHibrido(g, estado, "numpy").predecir(x[val], t[val])
        fase = h[val] % 3 == 0
        for tramo, sel in (("horario Kaggle", fase), ("desde el día 23", fase & (t[val] >= f"{corte[:6]}2300")),
                          ("todas las horas", slice(None))):
            if isinstance(sel, np.ndarray) and not sel.any():
                continue
            score, rmse = metricas(pred[sel], y[val][sel], clima[h[val][sel]])
            print(f"{corte} | {tramo} | {version} | skill {score:.6f} | RMSE {rmse}", flush=True)


def entrenar(datos, destino):
    with tempfile.TemporaryDirectory() as temp:
        entrenar_v7(datos, Path(temp))
        with np.load(Path(temp) / "cordillera_v7.npz", allow_pickle=False) as archivo:
            base = dict(archivo)
    g, lat, lon, t, _, x, h, y = cargar(datos)
    ent = np.flatnonzero(t < FIN_OFICIAL)
    if len(ent) != len(t):
        raise ValueError("El entrenamiento rebasa el periodo oficial.")
    base.update(ajuste_anclado(g, lat, lon, x, h, y, ent, dias_antes(t, FIN_OFICIAL), base))
    with np.load(datos / "test.npz", allow_pickle=False) as archivo:
        tiempos = archivo["times"]
        if min(tiempos) <= max(t):
            raise ValueError("Se solapan entrenamiento y prueba.")
        x_test = ventanas(archivo["X"], tiempos)
    pred = ModeloHibrido(g, base, "numpy").predecir(x_test, tiempos)
    destino.mkdir(parents=True, exist_ok=True)
    pesos, csv = destino / "cordillera_v8.npz", destino / "submission_v8.csv"
    np.savez_compressed(pesos, **base)
    exportar_csv(datos, csv, pred, tiempos, g.forma)
    for ruta in (pesos, csv):
        print(f"{ruta.name} | {ruta.stat().st_size:,} bytes | SHA-256 {hashlib.sha256(ruta.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=ROOT / "data")
    parser.add_argument("--destino", type=Path, default=ROOT / "salidas" / "candidato_v8")
    parser.add_argument("--validar", choices=VENTANAS_VALIDACION, help="compara v7 y v8 antes del ajuste final")
    args = parser.parse_args()
    if args.validar:
        validar(args.datos, args.validar)
    else:
        entrenar(args.datos, args.destino)
