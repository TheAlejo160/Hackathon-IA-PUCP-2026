"""Piloto V22: U5 con más capacidad (base 48/64) frente a U5 de V18, mismas semillas y cortes.

Reutiliza los cachés causales de V18 para las demás ramas y la corrección V17. Solo cambia U5.
Decide si merece extenderse a los doce tramos; no genera CSV.
"""
import argparse
import json
import subprocess
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from train import experimento_v17 as v17
from train import experimento_v18_bagging as v18
from train.diagnosticar_v18 import cargar_ramas, corregir
from train.experimento_v14 import cargar_bloques_hasta_v13, entrenar_u5_geo

CORTES = ("2024060100", "2024061600")
ANCHO = dict(base_ch=48, base_sin=64)
DESTINO = v18.SALIDAS / "experimentos_v22_u5_ancha_mps"
EXPERIMENTO_V18 = v18.SALIDAS / "experimentos_v19_base_v18_mps"


def evaluar(datos, destino):
    inicio = perf_counter()
    registro = v18._leer_json(EXPERIMENTO_V18 / "resultados_v18.json")
    g, terreno, t, x, h, y, bloques = cargar_bloques_hasta_v13(datos, *v18.CACHES[:2], False)
    gfs, ns, ew = v17.preparar_gfs(g, x)
    tendencia = gfs - v17.interpolar_paso(g, x[:, 0])
    v10, expertos, disponibles = v17.cargar_predicciones_v10(t, y, v18.CACHES[0])
    historico = {(f["corte"], f["tramo"]): f for f in v18._leer_json(v18.INFORME_V14)["detalle"][v18.PERFIL_V14]
                 if not f["adicional"]}
    dispositivo = v18._mps()
    entrenador = partial(entrenar_u5_geo, **ANCHO)
    cache = destino / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    filas, entrenamientos = [], {}
    for bloque in bloques:
        corte, idx = bloque["corte"], bloque["idx"]
        if corte not in CORTES:
            continue
        anteriores = t < corte
        n_ent = int(anteriores.sum())
        ramas, _, _ = v18._control_v14(bloque, v18._rutas_v14(v18.CACHES, corte), n_ent, historico)
        promedio = cargar_ramas(EXPERIMENTO_V18 / "cache", registro, corte, ramas, ramas["u5"].shape, n_ent)
        anchas = []
        for semilla in v18.semillas_rama("u5", corte):
            ruta = cache / f"{corte}-u5ancha-{semilla}.npz"
            firma = json.dumps([corte, semilla, ANCHO, torch.__version__], sort_keys=True)
            pred, costo = v18._cache_causal(ruta, entrenador, (g, terreno, x, h, y[:n_ent], t), idx,
                                           corte, semilla, dispositivo, firma)
            entrenamientos[ruta.stem] = dict(costo, sha256=v17.sha256(ruta))
            anchas.append(pred)
        candidato = promedio | {"u5": np.mean(anchas, axis=0)}
        rff_m = v17.ajustar_rff(np.flatnonzero(anteriores & disponibles & (h > 0)),
                                h, y, terreno, gfs, ns, ew, tendencia, v10, expertos)
        h0_m = v17.ajustar_h0(np.flatnonzero(anteriores), h, y, gfs, ns, ew)
        cero = h[idx] == 0
        h0 = v17.predecir_h0(idx[cero], gfs, ns, ew, h0_m)
        rff = v17.predecir_rff(idx[~cero], h, terreno, gfs, ns, ew, tendencia, v10, expertos, rff_m)
        pred18 = corregir(v18.mezclar_v14(bloque["v11"], promedio), promedio["u5"], cero, h0, rff)
        pred22 = corregir(v18.mezclar_v14(bloque["v11"], candidato), candidato["u5"], cero, h0, rff)
        for fila in v18.evaluar_tramos(bloque, pred18, pred22):
            fila["v18"], fila["v22"] = fila.pop("v14"), fila.pop("bagging")
            filas.append(fila)
            print(f"{corte} · {fila['tramo']} · Δ V22−V18 {fila['delta_skill']:+.8f}", flush=True)
    aprobado = all(f["delta_skill"] > v18.DELTA_MINIMO
                   and max(f["delta_rmse_relativo"].values()) <= v18.REGRESION_MAXIMA for f in filas)
    return {
        "etapa": "piloto de desarrollo reutilizado (cortes 1 y 16 de junio)",
        "hipotesis": "U5 es la rama de mayor peso y mayor aporte; más capacidad reduce su sesgo de modelo.",
        "cambio": ANCHO, "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dispositivo": str(dispositivo), "entrenamientos": entrenamientos,
        "criterio": {"delta_minimo": v18.DELTA_MINIMO, "regresion_maxima": v18.REGRESION_MAXIMA},
        "aprobado_para_extender": bool(aprobado), "segundos": round(perf_counter() - inicio, 1), "detalle": filas,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=v18.ROOT / "data")
    args = parser.parse_args()
    torch.set_num_threads(4)
    informe = evaluar(args.datos.resolve(), DESTINO)
    v18._guardar_json(DESTINO / "resultados_v22.json", informe)
    print("aprobado_para_extender:", informe["aprobado_para_extender"])
