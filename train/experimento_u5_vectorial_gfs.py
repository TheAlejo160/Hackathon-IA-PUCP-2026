"""Evalúa la U5 vectorial en U/V donde GFS predice viento de al menos 6 m/s."""
import argparse
import fcntl
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from train import experimento_v18_bagging as v18
from train.continuar_u4_geografica import publicar
from train.experimento_u5_sin_rapidez import BASE, DESTINO_VECTORIAL, comparar

UMBRAL_GFS = 6.0
DESTINO = v18.SALIDAS / "experimentos_u5_vectorial_gfs"
NOMBRE = "u5_vectorial_gfs"


def mezclar_viento(original, vectorial, viento_gfs):
    if original.shape != vectorial.shape or original.shape[:-1] != viento_gfs.shape:
        raise ValueError("Los mapas U5 y la máscara GFS deben estar alineados.")
    salida = original.copy()
    viento = viento_gfs >= UMBRAL_GFS
    salida[..., 2:][viento] = vectorial[..., 2:][viento]
    return salida


def leer(prediccion, declarado):
    if v18.v17.sha256(prediccion) != declarado["sha256"]:
        raise ValueError(f"El pronóstico no coincide con su hash: {prediccion}")
    with np.load(prediccion, allow_pickle=False) as archivo:
        return archivo["pred"]


def ejecutar(datos, destino):
    inicio = perf_counter()
    ruta_base = BASE / "resultados_v18.json"
    ruta_vec = DESTINO_VECTORIAL / "resultados_v18.json"
    original = v18._leer_json(ruta_base)
    vectorial = v18._leer_json(ruta_vec)
    if vectorial["hipotesis"] != "u5_vectorial" or vectorial["sha256"] != original["sha256"]:
        raise ValueError("Los resultados U5 no proceden de la misma referencia.")
    huellas = original["sha256"] | original["sha256_cache_v14"]
    if v18._huellas(v18.ROOT / p for p in huellas) != huellas:
        raise ValueError("La referencia V18 cambió.")
    for nombre in ("train.npz", "static.npz"):
        ruta = datos / nombre
        clave = str(ruta.relative_to(v18.ROOT) if ruta.is_relative_to(v18.ROOT) else ruta)
        if clave not in huellas:
            raise ValueError(f"Falta el archivo oficial de referencia: {nombre}")

    g, _, _, t, _, x, _, _ = v18.cargar(datos)
    viento = {}
    for corte in v18.CORTES:
        fin = v18.v17.CORTES[v18.v17.CORTES.index(corte) + 1]
        idx = (t >= corte) & (t < fin)
        gfs = v18.v17.interpolar_paso(g, x[idx, 2])
        viento[corte] = np.hypot(gfs[..., 2], gfs[..., 3])

    cache = destino / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    entrenamientos = original["entrenamientos"].copy()
    firmas = v18._huellas((ruta_base, ruta_vec, Path(__file__)))
    for nombre, costo in original["entrenamientos"].items():
        src = BASE / "cache" / f"{nombre}.npz"
        dst = cache / src.name
        corte, rama, _ = nombre.split("-")
        if rama != "u5":
            if not dst.exists():
                dst.symlink_to(src)
            continue
        vec = DESTINO_VECTORIAL / "cache" / src.name
        costo_vectorial = vectorial["entrenamientos"][nombre]
        if costo_vectorial["ultima_hora_entrenada"] != costo["ultima_hora_entrenada"]:
            raise ValueError(f"Los entrenamientos U5 tienen diferentes cortes: {nombre}")
        pred = mezclar_viento(leer(src, costo), leer(vec, costo_vectorial), viento[corte])
        v18._guardar_npz(dst, pred=pred, firma=json.dumps(firmas, sort_keys=True))
        entrenamientos[nombre] = costo | {"sha256": v18.v17.sha256(dst)}

    manifiesto = original | {"entrenamientos": entrenamientos, "hipotesis": NOMBRE, "fuentes_mezcla_sha256": firmas}
    v18._guardar_json(destino / "resultados_v18.json", manifiesto)
    reporte = comparar(datos, destino, NOMBRE, inicio)
    reporte["resumen"]["umbral_gfs_ms"] = UMBRAL_GFS
    return reporte


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=v18.ROOT / "data")
    parser.add_argument("--destino", type=Path, default=DESTINO)
    parser.add_argument("--publicar-main", action="store_true")
    args = parser.parse_args()
    args.destino.mkdir(parents=True, exist_ok=True)
    with (args.destino / ".ejecucion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        informe = args.destino / "resultados_u5_vectorial_gfs.json"
        reporte = v18._leer_json(informe) if informe.exists() else ejecutar(args.datos.resolve(), args.destino)
        v18._guardar_json(informe, reporte)
        if args.publicar_main:
            publicar(reporte, "piloto U5 vectorial en viento ≥6 m/s según GFS")
