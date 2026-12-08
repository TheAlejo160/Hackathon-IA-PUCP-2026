"""V24: U5 con pérdida auxiliar de presión de vapor (Magnus); en el ensamble V18 solo cambia RH.

Fases: piloto (16 may y 16 jun), desarrollo (12 tramos), independiente (16 abr–1 may) y decidir.
"""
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
from train.diagnosticar_humedad_v18 import mezcla, reconstruir
from train.diagnosticar_v18 import corregir
from train.entrenar_u5_vectorial import entrenar_u5_vectorial
from train.experimento_v14 import cargar_bloques_hasta_v13

PESO_VAPOR = 0.25
DESTINO = v18.SALIDAS / "experimentos_v24_vapor_mps"
PILOTO = ("2024051600", "2024061600")
PROTOCOLO = {
    "declarado": "2026-12-08 15:40 Lima, antes de entrenar cualquier semilla de la variante",
    "cambio": {"u5": f"pérdida V14 + {PESO_VAPOR} · ((e_pred − e_WRF)/σ_e)², e por Magnus (17,67; 243,5); "
                     "σ_e = RMS de la anomalía horaria de e WRF con horas < corte; mismo peso por canal y "
                     "por extremo que RH", "ensamble": "V18 con U5 sustituida solo en RH; T, U y V idénticos"},
    "semillas": "las tres de V18 en cada corte (original, +10 000, +20 000), todas reentrenadas",
    "piloto": "16 may y 16 jun: los 6 tramos deben pasar el gate de desarrollo para seguir",
    "desarrollo": v23.PROTOCOLO["desarrollo"], "independiente": v23.PROTOCOLO["independiente"],
    "delta_minimo": v18.DELTA_MINIMO, "regresion_maxima": v18.REGRESION_MAXIMA,
}
ENTRENADOR = partial(entrenar_u5_vectorial, peso_vapor=PESO_VAPOR)


def obtener(clave, semilla, entrada, idx, n_ent, dispositivo, costos):
    ruta = DESTINO / "cache" / f"{clave}-u5vapor-{semilla}.npz"
    firma = json.dumps([clave, semilla, str(torch.__version__), PROTOCOLO["cambio"],
                        v18.v17.sha256(Path(__file__).with_name("entrenar_u5_vectorial.py"))], sort_keys=True)
    pred, costo = v18._cache_causal(ruta, ENTRENADOR, entrada, idx, clave[:10], semilla, dispositivo, firma)
    if costo["n_ent"] != n_ent:
        raise ValueError(f"Horas de ajuste inesperadas: {ruta}")
    costos[ruta.stem] = dict(costo, sha256=v18.v17.sha256(ruta))
    v18._guardar_json(DESTINO / f"avance-{clave}.json", costos)
    return pred


def solo_rh(u5, variante):
    u5 = u5.copy()
    u5[..., 0] = variante[..., 0]
    return u5


def desarrollo(datos, cortes_pedidos):
    cortes, t, x, h, (g, terreno, y) = reconstruir(datos)
    dispositivo, costos, filas = v18._mps(), {}, []
    for clave, c in cortes.items():
        if cortes_pedidos and clave not in cortes_pedidos:
            continue
        idx, n_ent = c["bloque"]["idx"], c["n_ent"]
        entrada = g, terreno, x, h, y[:n_ent], t
        preds = [obtener(clave, s, entrada, idx, n_ent, dispositivo, costos) for s in v23.semillas_v18(clave, "u5")]
        v11, ramas = c["bloque"]["v11"], dict(c["ramas"])
        p18 = corregir(mezcla(v11, ramas), ramas["u5"], c["cero"], c["h0"], c["rff"])
        if not np.allclose(p18, c["p18"], atol=1e-4):
            raise ValueError(f"No se reprodujo V18 en {clave}.")
        ramas["u5"] = solo_rh(ramas["u5"], v18.media_semillas(preds[0], preds[1:]))
        p24 = corregir(mezcla(v11, ramas), ramas["u5"], c["cero"], c["h0"], c["rff"])
        if not np.array_equal(p24[..., 1:], c["p18"][..., 1:]):
            raise ValueError("La variante modificó T, U o V.")
        filas += v23.comparar(c["bloque"], c["p18"], p24, t)
    return {"fase": "desarrollo", "cortes": sorted(cortes_pedidos or cortes), "entrenamientos": costos,
            "detalle": filas}


def independiente(datos):
    g, terreno, t, x, h, y, bloques = cargar_bloques_hasta_v13(datos, *v18.CACHES[:2], False)
    corte = v23.CORTE_INDEPENDIENTE
    bloque = next(b for b in bloques if b["corte"] == corte)
    idx, n_ent = bloque["idx"], int(np.searchsorted(t, corte))
    entrada, dispositivo, costos = (g, terreno, x, h, y[:n_ent], t), v18._mps(), {}
    funciones = v23.entrenadores(datos)
    ramas = {}
    for nombre, rama in (("u4", "u4"), ("u5", "u5")):  # V18 de abril, ya en la caché de V23.
        p = [v23.obtener(corte + "i", nombre, s, funciones[nombre], entrada, idx, n_ent, dispositivo, costos)
             for s in v18.semillas_rama(rama, corte)]
        ramas[nombre] = v18.media_semillas(p[0], p[1:])
    p = [obtener(corte + "i", s, entrada, idx, n_ent, dispositivo, costos) for s in v18.semillas_rama("u5", corte)]
    base = bloque["v11"]  # V10 causal: el corte aún no tiene historia para V11.
    neutras = dict.fromkeys(v18.PESOS, base)
    ref = mezcla(base, neutras | ramas)
    cand = mezcla(base, neutras | ramas | {"u5": solo_rh(ramas["u5"], v18.media_semillas(p[0], p[1:]))})
    return {"fase": "independiente (16 abr–1 may 2024, base V10 causal, sin corrección V17)",
            "entrenamientos": costos, "detalle": v23.comparar(bloque, ref, cand, t)}


def decidir():
    dev = v18._leer_json(DESTINO / "desarrollo.json")
    ind = v18._leer_json(DESTINO / "independiente.json")
    tramos_ind = [f for f in ind["detalle"] if f["tramo"] in ("horario CSV", "todas las horas")]
    claves = [(f["corte"], f["tramo"]) for f in dev["detalle"]]
    if len(claves) != 12 or len(set(claves)) != 12 or len(tramos_ind) != 2:
        raise ValueError(f"Faltan tramos: desarrollo {len(set(claves))}/12, independiente {len(tramos_ind)}/2")
    resumen = {
        "tramos_desarrollo": len(dev["detalle"]),
        "desarrollo_aprobados": sum(map(v23.pasa, dev["detalle"])),
        "delta_medio_desarrollo": float(np.mean([f["delta_skill"] for f in dev["detalle"]])),
        "delta_minimo_desarrollo": min(f["delta_skill"] for f in dev["detalle"]),
        "independiente_aprobado": all(v23.pasa(f, exigir_ic=True) for f in tramos_ind),
    }
    resumen["aprobado"] = (resumen["tramos_desarrollo"] == 12 and resumen["desarrollo_aprobados"] == 12
                           and resumen["independiente_aprobado"])
    return {"protocolo": PROTOCOLO, "resumen": resumen,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v18.ROOT, text=True).strip()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase", choices=("piloto", "desarrollo", "independiente", "decidir"), required=True)
    parser.add_argument("--cortes", nargs="*", help="Claves de corte; por defecto, las de la fase.")
    parser.add_argument("--datos", type=Path, default=v18.ROOT / "data")
    args = parser.parse_args()
    if args.cortes and args.fase in ("independiente", "decidir"):
        parser.error("--cortes solo aplica a piloto y desarrollo")
    (DESTINO / "cache").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.fase == "decidir":
        informe = decidir()
        v18._guardar_json(DESTINO / "resultados_v24.json", informe)
        print(json.dumps(informe["resumen"], indent=1))
        return
    cortes = tuple(args.cortes or (PILOTO if args.fase == "piloto" else ()))
    sufijo = "-".join(cortes) if args.cortes else args.fase
    with (DESTINO / f".{sufijo}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inicio = perf_counter()
        datos = args.datos.resolve()
        informe = independiente(datos) if args.fase == "independiente" else desarrollo(datos, cortes)
        informe |= {"protocolo": PROTOCOLO, "segundos": round(perf_counter() - inicio, 1)}
        nombre = "desarrollo" if args.fase == "desarrollo" and not args.cortes else sufijo
        v18._guardar_json(DESTINO / f"{nombre}.json", informe)
        aprobados = sum(map(v23.pasa, informe["detalle"])) if args.fase != "independiente" else None
        print(json.dumps({"tramos": len(informe["detalle"]), "aprobados": aprobados}), flush=True)


if __name__ == "__main__":
    main()
