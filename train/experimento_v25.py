"""V25: V18 con U4 geográfica completa y U5 ancha solo en RH y T (U/V de U5 quedan como en V18).

La división por canales sale de la atribución de V23 sobre los doce tramos de desarrollo, por lo que
el 12/12 no es ciego: la prueba que decide es el bloque 1–16 abr 2024, no usado con estas ramas.
Fases: desarrollo (mapas en caché de V23), independiente (entrena U4/U4geo/U5/U5ancha en 0401) y decidir.
"""
import argparse
import fcntl
import json
import subprocess
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from train import experimento_v18_bagging as v18
from train import experimento_v23 as v23
from train.diagnosticar_humedad_v18 import mezcla, reconstruir
from train.diagnosticar_v18 import corregir
from train.experimento_v14 import cargar_bloques_hasta_v13

DESTINO = v18.SALIDAS / "experimentos_v25_mps"
CANALES_U5 = (0, 1)  # RH y T
CORTE_INDEPENDIENTE = "2024040100"
SECUNDARIO = v23.CORTE_INDEPENDIENTE  # 16 abr: ya visto por V23; se reporta, no decide.
PROTOCOLO = {
    "declarado": "2026-12-08 16:10 Lima, antes de combinar los mapas y de entrenar el bloque del 1 de abril",
    "cambio": {"u4": "U4 geográfica (todas las salidas)", "u5": "U5 ancha 48/64 solo en RH y T",
               "resto": "pesos, semillas, M1, V11 y corrección V17 idénticos a V18"},
    "origen": "atribución V23 en desarrollo: U5 ancha mejora T el 16 may y su viento rompe el 23 jun",
    "desarrollo": v23.PROTOCOLO["desarrollo"],
    "independiente": "1–16 abr 2024 (ajuste con horas < 1 abr; base V10 causal, sin V17), horario CSV y todas "
                     "las horas: Δskill > 0, límite inferior del IC95 bootstrap por días > 0, regresión por canal "
                     "≤ +0,5 %. Se informan también extremos y el bloque 16 abr, ya visto por V23.",
    "delta_minimo": v18.DELTA_MINIMO, "regresion_maxima": v18.REGRESION_MAXIMA,
}


def canales(base, variante, idx=CANALES_U5):
    out = base.copy()
    out[..., list(idx)] = variante[..., list(idx)]
    return out


def con_v25(ramas, u4geo, u5ancha):
    return ramas | {"u4": u4geo, "u5": canales(ramas["u5"], u5ancha)}


def desarrollo(datos):
    cortes, t, x, h, (g, terreno, y) = reconstruir(datos)
    funciones, dispositivo = v23.entrenadores(datos), v18._mps()
    costos, filas = {}, []
    for clave, c in cortes.items():
        idx, n_ent = c["bloque"]["idx"], c["n_ent"]
        entrada = g, terreno, x, h, y[:n_ent], t
        nuevas = {}
        for nombre, rama in (("u4geo", "u4"), ("u5ancha", "u5")):
            p = [v23.obtener(clave, nombre, s, funciones[nombre], entrada, idx, n_ent, dispositivo, costos)
                 for s in v23.semillas_v18(clave, rama)]
            nuevas[nombre] = v18.media_semillas(p[0], p[1:])
        v11 = c["bloque"]["v11"]
        p18 = corregir(mezcla(v11, c["ramas"]), c["ramas"]["u5"], c["cero"], c["h0"], c["rff"])
        if not np.allclose(p18, c["p18"], atol=1e-4):
            raise ValueError(f"No se reprodujo V18 en {clave}.")
        ramas = con_v25(c["ramas"], nuevas["u4geo"], nuevas["u5ancha"])
        p25 = corregir(mezcla(v11, ramas), ramas["u5"], c["cero"], c["h0"], c["rff"])
        filas += v23.comparar(c["bloque"], c["p18"], p25, t)
    return {"fase": "desarrollo (12 tramos, mapas reutilizados de V23)", "entrenamientos": costos, "detalle": filas}


def independiente(datos, corte):
    g, terreno, t, x, h, y, bloques = cargar_bloques_hasta_v13(datos, *v18.CACHES[:2], False)
    bloque = next(b for b in bloques if b["corte"] == corte)
    idx, n_ent = bloque["idx"], int(np.searchsorted(t, corte))
    entrada, dispositivo, costos = (g, terreno, x, h, y[:n_ent], t), v18._mps(), {}
    funciones, ramas = v23.entrenadores(datos), {}
    destino = DESTINO if corte == CORTE_INDEPENDIENTE else v23.DESTINO  # 16 abr: reutiliza la caché de V23.
    with patch.object(v23, "DESTINO", destino):
        for nombre, rama in (("u4", "u4"), ("u4geo", "u4"), ("u5", "u5"), ("u5ancha", "u5")):
            p = [v23.obtener(corte + "i", nombre, s, funciones[nombre], entrada, idx, n_ent, dispositivo, costos)
                 for s in v18.semillas_rama(rama, corte)]
            ramas[nombre] = v18.media_semillas(p[0], p[1:])
    base = bloque["v11"]  # V10 causal: estos cortes no tienen historia para V11.
    neutras = dict.fromkeys(v18.PESOS, base)
    ref_ramas = neutras | {"u4": ramas["u4"], "u5": ramas["u5"]}
    ref = mezcla(base, ref_ramas)
    cand = mezcla(base, con_v25(ref_ramas, ramas["u4geo"], ramas["u5ancha"]))
    return {"fase": f"independiente ({corte}, base V10 causal, sin corrección V17)", "n_ent": n_ent,
            "entrenamientos": costos, "detalle": v23.comparar(bloque, ref, cand, t)}


def decidir():
    dev = v18._leer_json(DESTINO / "desarrollo_v25.json")
    ind = v18._leer_json(DESTINO / f"independiente_{CORTE_INDEPENDIENTE}.json")
    claves = [(f["corte"], f["tramo"]) for f in dev["detalle"]]
    tramos_ind = [f for f in ind["detalle"] if f["tramo"] in ("horario CSV", "todas las horas")]
    if len(claves) != 12 or len(set(claves)) != 12 or len(tramos_ind) != 2:
        raise ValueError(f"Faltan tramos: desarrollo {len(set(claves))}/12, independiente {len(tramos_ind)}/2")
    resumen = {
        "tramos_desarrollo": 12,
        "desarrollo_aprobados": sum(map(v23.pasa, dev["detalle"])),
        "delta_medio_desarrollo": float(np.mean([f["delta_skill"] for f in dev["detalle"]])),
        "delta_minimo_desarrollo": min(f["delta_skill"] for f in dev["detalle"]),
        "independiente_aprobado": all(v23.pasa(f, exigir_ic=True) for f in tramos_ind),
    }
    resumen["aprobado"] = resumen["desarrollo_aprobados"] == 12 and resumen["independiente_aprobado"]
    return {"protocolo": PROTOCOLO, "resumen": resumen,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v18.ROOT, text=True).strip()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase", choices=("desarrollo", "independiente", "decidir"), required=True)
    parser.add_argument("--corte", default=CORTE_INDEPENDIENTE, choices=(CORTE_INDEPENDIENTE, SECUNDARIO))
    parser.add_argument("--datos", type=Path, default=v18.ROOT / "data")
    args = parser.parse_args()
    (DESTINO / "cache").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    if args.fase == "decidir":
        informe = decidir()
        v18._guardar_json(DESTINO / "resultados_v25.json", informe)
        print(json.dumps(informe["resumen"], indent=1))
        return
    nombre = "desarrollo_v25" if args.fase == "desarrollo" else f"independiente_{args.corte}"
    with (DESTINO / f".{nombre}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inicio = perf_counter()
        datos = args.datos.resolve()
        informe = desarrollo(datos) if args.fase == "desarrollo" else independiente(datos, args.corte)
        informe |= {"protocolo": PROTOCOLO, "segundos": round(perf_counter() - inicio, 1)}
        informe = json.loads(json.dumps(informe, default=lambda o: o.item()))  # escalares NumPy del tramo control
        v18._guardar_json(DESTINO / f"{nombre}.json", informe)
        ok = sum(v23.pasa(f, exigir_ic=args.fase == "independiente") for f in informe["detalle"])
        print(json.dumps({"tramos": len(informe["detalle"]), "aprobados": ok}), flush=True)


if __name__ == "__main__":
    main()
