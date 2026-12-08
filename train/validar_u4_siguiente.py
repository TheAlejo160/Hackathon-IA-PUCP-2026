"""Extiende la referencia V18 a mayo o mide una mezcla fija de U4."""
import argparse
import fcntl
import subprocess
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from train import experimento_v18_bagging as v18
from train.continuar_u4_geografica import publicar
from train.diagnosticar_v18 import diagnosticar
from train.experimento_u4_geografica import BASE, DESTINO, pasa_piloto

TRAMOS_MAYO = {
    "2024050100": ("horario CSV", "todas las horas"),
    "2024051600": v18.TRAMOS,
}
FACTOR_GEO = np.float32(1.25)


def medir_mayo(datos, corte, publicar_main):
    dia = corte[6:8]
    destino = v18.SALIDAS / f"experimentos_v18_mayo{dia}_mps"
    destino.mkdir(parents=True, exist_ok=True)
    informe = destino / "resultados_v18.json"
    with (destino / ".ejecucion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not informe.exists() or v18._leer_json(informe)["resumen"]["estado"] != "medido":
            torch.set_num_threads(4)
            with patch.dict(v18.TRAMOS_POR_CORTE, TRAMOS_MAYO):
                v18.evaluar(datos, destino, (corte,))
        reporte = diagnosticar(datos, destino, destino / "diagnostico_v18.json")
        if publicar_main:
            publicar(reporte, f"comparación V17–V18 · {int(dia)} de mayo")


def medir_mezcla(datos, publicar_main):
    inicio = perf_counter()
    referencia = v18._leer_json(BASE / "resultados_v18.json")
    avance = v18._leer_json(DESTINO / "avance.json")
    piloto = v18._leer_json(DESTINO / "resultados_u4_geografica.json")
    mapas = {}
    for corte in v18.CORTES:
        semillas = v18.semillas_rama("u4", corte)
        mapa_base = v18._rutas_v14(v18.CACHES, corte)["u4"]
        rutas_base = [mapa_base, *(BASE / "cache" / f"{corte}-u4-{s}.npz" for s in semillas[1:])]
        firma_ruta = str(mapa_base.relative_to(v18.ROOT))
        firmas_base = [referencia["sha256_cache_v14"][firma_ruta], *(
            referencia["entrenamientos"][p.stem]["sha256"] for p in rutas_base[1:]
        )]
        rutas_geo = [DESTINO / "cache" / f"{corte}-u4-geo-{semilla}.npz" for semilla in semillas]
        firmas_geo = [avance["entrenamientos"][p.stem]["sha256"] for p in rutas_geo]
        promedio_base = promedio_verificado(rutas_base, firmas_base)
        promedio_geo = promedio_verificado(rutas_geo, firmas_geo)
        mapas[corte] = promedio_base + FACTOR_GEO * (promedio_geo - promedio_base)
    reporte = diagnosticar(datos, BASE, DESTINO / "comparacion_mezcla_125.json", u4_geo=mapas)
    resumen = piloto["resumen"] | {
        "piloto": pasa_piloto(reporte["detalle"]),
        "factor_geo": float(FACTOR_GEO),
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v18.ROOT, text=True).strip(),
        "segundos": round(perf_counter() - inicio, 2),
    }
    reporte["resumen"] = resumen
    v18._guardar_json(DESTINO / "resultados_mezcla_125.json", reporte)
    if publicar_main:
        publicar(reporte, "mezcla U4 geográfica ×1,25")


def promedio_verificado(rutas, firmas):
    mapas = []
    for ruta, firma in zip(rutas, firmas, strict=True):
        if v18.v17.sha256(ruta) != firma:
            raise ValueError(f"El pronóstico no coincide con el hash registrado: {ruta}")
        with np.load(ruta, allow_pickle=False) as archivo:
            mapas.append(archivo["pred"])
    return v18.media_semillas(mapas[0], mapas[1:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paso", choices=("mayo", "mezcla"))
    parser.add_argument("--corte", choices=tuple(TRAMOS_MAYO), default="2024051600")
    parser.add_argument("--datos", type=Path, default=v18.ROOT / "data")
    parser.add_argument("--publicar-main", action="store_true")
    args = parser.parse_args()
    if args.paso == "mayo":
        medir_mayo(args.datos.resolve(), args.corte, args.publicar_main)
    else:
        medir_mezcla(args.datos.resolve(), args.publicar_main)
