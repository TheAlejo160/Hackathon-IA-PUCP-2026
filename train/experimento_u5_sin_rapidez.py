"""Pruebas pareadas del término auxiliar de viento en las semillas extra U5."""
import argparse
import fcntl
import json
import subprocess
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from train import experimento_v18_bagging as v18
from train.continuar_u4_geografica import publicar
from train.diagnosticar_v18 import diagnosticar
from train.entrenar_u5_vectorial import entrenar_u5_vectorial
from train.experimento_v14 import cargar_bloques_hasta_v13
from train.experimento_u4_geografica import BASE

DESTINO = v18.SALIDAS / "experimentos_u5_sin_rapidez_mps"
DESTINO_VECTORIAL = v18.SALIDAS / "experimentos_u5_vectorial_mps"


def preparar(datos, destino, vectorial=False):
    inicio = perf_counter()
    informe_base = BASE / "resultados_v18.json"
    registro = v18._leer_json(informe_base)
    if (registro["resumen"]["estado"] != "medido" or tuple(registro["configuracion"]["cortes"]) != v18.CORTES
            or registro["resumen"]["tramos_medidos"] != 5):
        raise ValueError("Faltan los cinco tramos de desarrollo de la referencia V18.")
    huellas_base = registro["sha256"] | registro["sha256_cache_v14"]
    if v18._huellas(v18.ROOT / ruta for ruta in huellas_base) != huellas_base:
        raise ValueError("La referencia V18 cambió desde su ajuste causal.")
    for nombre in ("train.npz", "static.npz"):
        ruta = datos / nombre
        clave = str(ruta.relative_to(v18.ROOT) if ruta.is_relative_to(v18.ROOT) else ruta)
        if clave not in huellas_base:
            raise ValueError(f"Falta el archivo oficial de referencia: {nombre}")
    fuentes = [informe_base, Path(__file__), Path(__file__).with_name("diagnosticar_v18.py")]
    if vectorial:
        fuentes.append(Path(__file__).with_name("entrenar_u5_vectorial.py"))
    huellas = v18._huellas(fuentes)
    g, terreno, t, x, h, y, bloques = cargar_bloques_hasta_v13(datos, *v18.CACHES[:2], False)
    dispositivo = v18._mps()
    cache = destino / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    entrenamientos = registro["entrenamientos"].copy()
    for nombre, costo in registro["entrenamientos"].items():
        ruta = BASE / "cache" / f"{nombre}.npz"
        if v18.v17.sha256(ruta) != costo["sha256"]:
            raise ValueError(f"El pronóstico V18 no coincide con su hash: {ruta}")
        if "-u5-" not in nombre:
            copia = cache / ruta.name
            if not copia.exists():
                copia.symlink_to(ruta)
    peso = 0.15 if vectorial else 0.0
    entrenador = entrenar_u5_vectorial if vectorial else partial(v18.ENTRENADORES["u5"], peso_rapidez=peso)
    nombre_variante = "u5_vectorial" if vectorial else "u5_sin_rapidez"
    for bloque in bloques:
        corte = bloque["corte"]
        if corte not in v18.CORTES or not bloque["evaluar"]:
            continue
        n_ent = int(np.searchsorted(t, corte))
        entrada = g, terreno, x, h, y[:n_ent], t
        for semilla in v18.semillas_rama("u5", corte)[1:]:
            ruta = cache / f"{corte}-u5-{semilla}.npz"
            firma = json.dumps([huellas, str(torch.__version__), corte, semilla, peso], sort_keys=True)
            _, costo = v18._cache_causal(ruta, entrenador, entrada, bloque["idx"], corte, semilla, dispositivo, firma)
            if costo["n_ent"] != n_ent:
                raise ValueError(f"Número inesperado de horas de ajuste en {ruta}")
            entrenamientos[ruta.stem] = dict(costo, sha256=v18.v17.sha256(ruta), ultima_hora_entrenada=str(t[n_ent - 1]))
            v18._guardar_json(destino / "avance.json", entrenamientos)
    manifiesto = registro | {"entrenamientos": entrenamientos, "hipotesis": nombre_variante}
    v18._guardar_json(destino / "resultados_v18.json", manifiesto)
    return comparar(datos, destino, nombre_variante, inicio)


def comparar(datos, destino, nombre_variante, inicio):
    referencia = diagnosticar(datos, BASE, destino / "control.json")
    variante = diagnosticar(datos, destino, destino / "variante.json")
    coincidencias = {(f["corte"], f["tramo"]): f for f in referencia["detalle"]}
    for fila in variante["detalle"]:
        original = coincidencias[fila["corte"], fila["tramo"]]
        nueva = fila["v18"]
        base = original["v18"]
        fila.update(v18=base, delta_skill=original["delta_skill"],
                    delta_u5_vs_v18=nueva["skill"] - base["skill"])
        fila[nombre_variante] = nueva
        print(f"{fila['corte']} · {fila['tramo']} · Δ U5−V18 {fila['delta_u5_vs_v18']:+.8f}", flush=True)
    tramos = variante["detalle"]
    limites_extremos = ("RH_seca", "RH_saturada", "rapidez_viento_intenso")
    pasa = len(tramos) == 5 and all(
        f["delta_u5_vs_v18"] > v18.DELTA_MINIMO
        and all(f[nombre_variante]["rmse"][c] <= (1 + v18.REGRESION_MAXIMA) * f["v18"]["rmse"][c]
                for c in v18.VARIABLES)
        and all(f[nombre_variante]["extremos"][e]["rmse"]
                <= (1 + v18.REGRESION_MAXIMA) * f["v18"]["extremos"][e]["rmse"]
                for e in limites_extremos if e in f["v18"]["extremos"])
        for f in tramos
    )
    return variante | {"referencia_v18_sha256": referencia["referencia_v18_sha256"], "resumen": {
        "piloto": pasa, "tramos_medidos": len(tramos), "epsilon": v18.DELTA_MINIMO,
        "regresion_relativa_maxima": v18.REGRESION_MAXIMA, "holdout_independiente_medido": False,
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v18.ROOT, text=True).strip(),
        "segundos": round(perf_counter() - inicio, 2),
    }}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=v18.ROOT / "data")
    parser.add_argument("--destino", type=Path)
    parser.add_argument("--vectorial", action="store_true")
    parser.add_argument("--publicar-main", action="store_true")
    args = parser.parse_args()
    destino = args.destino or (DESTINO_VECTORIAL if args.vectorial else DESTINO)
    destino.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with (destino / ".ejecucion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        nombre = "u5_vectorial" if args.vectorial else "u5_sin_rapidez"
        informe = destino / f"resultados_{nombre}.json"
        reporte = v18._leer_json(informe) if informe.exists() else preparar(args.datos.resolve(), destino, args.vectorial)
        v18._guardar_json(informe, reporte)
        if args.publicar_main:
            etiqueta = "piloto U5 con pérdida vectorial" if args.vectorial else "piloto U5 sin término escalar de rapidez"
            publicar(reporte, etiqueta)
