"""Pilotos causales de U5 aplicados solo a la humedad de V18."""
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
from train import experimento_v23 as v23
from train.continuar_u4_geografica import publicar
from train.diagnosticar_humedad_v18 import EXPERIMENTOS, mezcla, reconstruir
from train.diagnosticar_v18 import corregir
from train.entrenar_u5_vectorial import entrenar_u5_vectorial

CORTES = ("2024051600", "2024061600")
PESO_RH_SECA = 0.70
DESTINO = v18.SALIDAS / "experimentos_u5_rh_seca_mps"
DESTINO_TERMO = v18.SALIDAS / "experimentos_u5_termodinamica_mps"
DESTINO_UNIFORME = v18.SALIDAS / "experimentos_u5_temporal_uniforme_mps"


def verificar_controles(datos):
    referencias = [EXPERIMENTOS[c] / "resultados_v18.json" for c in CORTES]
    rutas = [*referencias, datos / "train.npz", datos / "static.npz", Path(__file__),
             Path(__file__).with_name("diagnosticar_humedad_v18.py"),
             Path(__file__).with_name("diagnosticar_v18.py")]
    huellas = v18._huellas(rutas)
    for corte, informe in zip(CORTES, referencias, strict=True):
        registro = v18._leer_json(informe)
        origen = registro["sha256"] | registro["sha256_cache_v14"]
        if v18._huellas(v18.ROOT / ruta for ruta in origen) != origen:
            raise ValueError(f"El control V18 cambió desde el ajuste causal: {corte}")
        for ruta, hash_real in v18._huellas(rutas[2:4]).items():
            if origen.get(ruta) != hash_real:
                raise ValueError(f"El control no usó los archivos oficiales indicados: {ruta}")
        for nombre, costo in registro["entrenamientos"].items():
            if not nombre.startswith(corte):
                continue
            src = informe.parent / "cache" / f"{nombre}.npz"
            if v18.v17.sha256(src) != costo["sha256"] or costo["ultima_hora_entrenada"] >= corte:
                raise ValueError(f"El pronóstico no coincide con el registro causal: {src}")
    return huellas


def evaluar(datos, destino, termodinamica=False, temporal_uniforme=False):
    inicio = perf_counter()
    huellas = verificar_controles(datos)
    if termodinamica or temporal_uniforme:
        huellas |= v18._huellas((Path(__file__).with_name("entrenar_u5_vectorial.py"),))
    cortes, tiempos, x, h, (g, terreno, y) = reconstruir(datos)
    informe_v23 = v23.DESTINO / "desarrollo_v23.json"
    referencia = {(f["corte"], f["tramo"]): f["v18"]["skill"]
                  for f in v18._leer_json(informe_v23)["detalle"]}
    cache = destino / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    dispositivo = v18._mps()
    if temporal_uniforme:
        entrenador = partial(entrenar_u5_vectorial, peso_temporal_uniforme=True)
        nombre, parametros = "u5_temporal_uniforme", {"peso_temporal": "uniforme", "peso_rh_seca": 0.35}
    elif termodinamica:
        entrenador = partial(entrenar_u5_vectorial, solo_termodinamica=True)
        nombre, parametros = "u5_termodinamica", {"objetivo": "RH y T", "peso_rh_seca": 0.35}
    else:
        entrenador = partial(v18.ENTRENADORES["u5"], peso_seco=PESO_RH_SECA)
        nombre, parametros = "u5_rh_seca", {"peso_rh_seca": PESO_RH_SECA}
    entrenamientos, filas = {}, []
    for corte in CORTES:
        contexto = cortes[corte]
        bloque, n_ent = contexto["bloque"], contexto["n_ent"]
        entrada = g, terreno, x, h, y[:n_ent], tiempos
        mapas = []
        for semilla in v18.semillas_rama("u5", corte)[1:]:
            ruta = cache / f"{corte}-{nombre}-{semilla}.npz"
            firma = json.dumps([huellas, str(torch.__version__), corte, semilla, parametros], sort_keys=True)
            pred, costo = v18._cache_causal(ruta, entrenador, entrada, bloque["idx"], corte, semilla, dispositivo, firma)
            if costo["n_ent"] != n_ent:
                raise ValueError(f"Horas de ajuste inesperadas: {ruta}")
            entrenamientos[ruta.stem] = dict(costo, sha256=v18.v17.sha256(ruta),
                                            ultima_hora_entrenada=str(tiempos[n_ent - 1]))
            v18._guardar_json(destino / "avance.json", entrenamientos)
            mapas.append(pred)
        original = contexto["ramas"]
        u5 = original["u5"].copy()
        u5[..., 0] = v18.media_semillas(contexto["semillas"]["u5"][0], mapas)[..., 0]
        ramas = original | {"u5": u5}
        pred = corregir(mezcla(bloque["v11"], ramas), u5, contexto["cero"], contexto["h0"], contexto["rff"])
        if not np.array_equal(pred[..., 1:], contexto["p18"][..., 1:]):
            raise ValueError("El piloto de humedad modificó temperatura o viento.")
        for fila in v23.comparar(bloque, contexto["p18"], pred, tiempos):
            if not np.isclose(fila["v18"]["skill"], referencia[corte, fila["tramo"]], rtol=0, atol=1e-10):
                raise ValueError("El piloto no reproduce el score de control V18.")
            fila[nombre] = fila.pop("v23")
            print(f"{corte} · {fila['tramo']} · Δ {nombre}−V18 {fila['delta_skill']:+.8f}", flush=True)
            filas.append(fila)

    esperados = {(c, t) for c in CORTES for t in v18.TRAMOS}
    pasa = len(filas) == len(esperados) and {(f["corte"], f["tramo"]) for f in filas} == esperados
    return {
        "etapa": "piloto de desarrollo reutilizado, solo RH",
        "referencia_v18_sha256": v18.v17.sha256(informe_v23),
        "cortes": list(CORTES),
        "fuentes_sha256": huellas,
        "entrenamientos": entrenamientos,
        "resumen": {
            "piloto": pasa and all(map(v23.pasa, filas)), "tramos_medidos": len(filas),
            **parametros, "epsilon": v18.DELTA_MINIMO,
            "regresion_relativa_maxima": v18.REGRESION_MAXIMA, "holdout_independiente_medido": False,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v18.ROOT, text=True).strip(),
            "segundos": round(perf_counter() - inicio, 2),
        },
        "detalle": filas,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=v18.ROOT / "data")
    parser.add_argument("--destino", type=Path)
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument("--termodinamica", action="store_true")
    modo.add_argument("--temporal-uniforme", action="store_true")
    parser.add_argument("--publicar-main", action="store_true")
    args = parser.parse_args()
    if args.temporal_uniforme:
        nombre, sugerido = "u5_temporal_uniforme", DESTINO_UNIFORME
        etiqueta = "piloto U5 con peso temporal uniforme"
    elif args.termodinamica:
        nombre, sugerido = "u5_termodinamica", DESTINO_TERMO
        etiqueta = "piloto U5 supervisado solo con RH y T"
    else:
        nombre, sugerido = "u5_rh_seca", DESTINO
        etiqueta = "piloto U5 con más peso para RH seca"
    destino = args.destino or sugerido
    destino.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with (destino / ".ejecucion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        informe = destino / f"resultados_{nombre}.json"
        reporte = v18._leer_json(informe) if informe.exists() else evaluar(
            args.datos.resolve(), destino, args.termodinamica, args.temporal_uniforme,
        )
        v18._guardar_json(informe, reporte)
        if args.publicar_main:
            publicar(reporte, etiqueta)
