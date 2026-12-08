"""V26: apilado causal por canal sobre mapas ya calculados (sin entrenar).

Familia: por canal c, U4 = (1 − a4[c])·U4_V18 + a4[c]·U4geo y U5 = (1 − a5[c])·U5_V18 + a5[c]·U5ancha,
con a4, a5 ∈ {0; 0,25; 0,5; 0,75; 1}. V18 = (0, 0), V23 = (1, 1), V25 = (1, [1, 1, 0, 0]).
Origen rodante: cada bloque se evalúa con α ajustados solo en bloques anteriores sin solape temporal.
"""
import argparse
import itertools
import json
import subprocess
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from train import experimento_v18_bagging as v18
from train import experimento_v23 as v23
from train import experimento_v25 as v25
from train.diagnosticar_humedad_v18 import mezcla, reconstruir
from train.diagnosticar_v18 import corregir
from train.experimento_v14 import cargar_bloques_hasta_v13

DESTINO = v18.SALIDAS / "experimentos_v26_mps"
REJILLA = (0.0, 0.25, 0.5, 0.75, 1.0)
ORDEN = ("2024040100", "2024041600", "2024050100", "2024051600", "2024060100", "2024061600", "2024062300")
# Bloques previos utilizables por cada bloque (0623 se solapa con la ventana 0616–0701).
PREVIOS = {b: ORDEN[:i] for i, b in enumerate(ORDEN)} | {"2024062300": ORDEN[:5]}
PROTOCOLO = {
    "declarado": "2026-12-08 17:50 Lima, antes de calcular cualquier α o métrica de V26",
    "familia": "α por canal para U4→U4geo y U5→U5ancha en la rejilla {0, .25, .5, .75, 1}",
    "ajuste": "maximiza la suma por bloque del skill por canal en horario CSV, solo con bloques previos",
    "evaluacion": "origen rodante en los 12 tramos de desarrollo con el gate de V23 (Δ > +0,0005, "
                  "regresión ≤ 0,5 % por canal y extremo) y en el bloque del 16 abr (α del 1 abr): Δ>0 e IC95>0",
    "final": "α ajustados con 0401, 0416, 0501, 0516, 0601 y 0616",
}


def _prohibido(*args, **kwargs):
    raise RuntimeError("V26 no entrena: falta un mapa en caché.")


SIN_ENTRENAR = dict.fromkeys(("u4", "u4geo", "u5", "u5ancha"), _prohibido)


def piezas_desarrollo(datos):
    cortes, t, x, h, (g, terreno, y) = reconstruir(datos)
    funciones, dispositivo, costos, piezas = SIN_ENTRENAR, v18._mps(), {}, {}
    for clave, c in cortes.items():
        idx, n_ent = c["bloque"]["idx"], c["n_ent"]
        entrada = g, terreno, x, h, y[:n_ent], t
        nuevas = {}
        for nombre, rama in (("u4geo", "u4"), ("u5ancha", "u5")):
            p = [v23.obtener(clave, nombre, s, funciones[nombre], entrada, idx, n_ent, dispositivo, costos)
                 for s in v23.semillas_v18(clave, rama)]
            nuevas[nombre] = v18.media_semillas(p[0], p[1:])
        v11, ramas = c["bloque"]["v11"], c["ramas"]

        def prediccion(u4, u5, c=c, v11=v11, ramas=ramas):
            r = ramas | {"u4": u4, "u5": u5}
            return corregir(mezcla(v11, r), u5, c["cero"], c["h0"], c["rff"])

        piezas[clave[:10]] = dict(clave=clave, bloque=c["bloque"], prediccion=prediccion, u4=ramas["u4"], u5=ramas["u5"],
                                  u4geo=nuevas["u4geo"], u5ancha=nuevas["u5ancha"], p18=c["p18"])
    return piezas, t


def piezas_abril(datos, t_ref):
    g, terreno, t, x, h, y, bloques = cargar_bloques_hasta_v13(datos, *v18.CACHES[:2], False)
    funciones, dispositivo, piezas = SIN_ENTRENAR, v18._mps(), {}
    for corte in ORDEN[:2]:
        bloque = next(b for b in bloques if b["corte"] == corte)
        idx, n_ent = bloque["idx"], int(np.searchsorted(t, corte))
        entrada, ramas, costos = (g, terreno, x, h, y[:n_ent], t), {}, {}
        destino = v25.DESTINO if corte == v25.CORTE_INDEPENDIENTE else v23.DESTINO
        with patch.object(v23, "DESTINO", destino):
            for nombre, rama in (("u4", "u4"), ("u4geo", "u4"), ("u5", "u5"), ("u5ancha", "u5")):
                p = [v23.obtener(corte + "i", nombre, s, funciones[nombre], entrada, idx, n_ent, dispositivo, costos)
                     for s in v18.semillas_rama(rama, corte)]
                ramas[nombre] = v18.media_semillas(p[0], p[1:])
        base = bloque["v11"]
        neutras = dict.fromkeys(v18.PESOS, base)

        def prediccion(u4, u5, base=base, neutras=neutras):
            return mezcla(base, neutras | {"u4": u4, "u5": u5})

        piezas[corte] = dict(clave=corte + "i", bloque=bloque, prediccion=prediccion, u4=ramas["u4"], u5=ramas["u5"],
                             u4geo=ramas["u4geo"], u5ancha=ramas["u5ancha"], p18=prediccion(ramas["u4"], ramas["u5"]))
    return piezas, t


def aplicar(p, a4, a5):
    a4, a5 = np.asarray(a4, np.float32), np.asarray(a5, np.float32)
    return p["prediccion"](p["u4"] + a4 * (p["u4geo"] - p["u4"]), p["u5"] + a5 * (p["u5ancha"] - p["u5"]))


def skill_canal(p, pred):
    b = p["bloque"]
    m = b["horas"] % 3 == 0
    wrf, clima = b["y"][m], b["clima"][m]
    rmse = np.sqrt(np.mean((pred[m] - wrf) ** 2, axis=(0, 1), dtype=np.float64))
    return 1.0 - rmse / np.sqrt(np.mean((clima - wrf) ** 2, axis=(0, 1), dtype=np.float64))


def tabla(piezas):
    """Skill por canal de cada bloque para cada par (a4, a5) de la rejilla, todos los canales a la vez."""
    return {k: {(a4, a5): skill_canal(p, aplicar(p, a4, a5)) for a4, a5 in itertools.product(REJILLA, REJILLA)}
            for k, p in piezas.items()}


def ajustar(tab, bloques):
    a4, a5 = np.zeros(4), np.zeros(4)
    if not bloques:
        return a4, a5
    for c in range(4):
        mejor = max(itertools.product(REJILLA, REJILLA),
                    key=lambda par: (sum(tab[b][par][c] for b in bloques), -par[0] - par[1]))
        a4[c], a5[c] = mejor
    return a4, a5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=v18.ROOT / "data")
    args = parser.parse_args()
    DESTINO.mkdir(parents=True, exist_ok=True)
    inicio, datos = perf_counter(), args.datos.resolve()
    piezas, t = piezas_desarrollo(datos)
    abril, t_abril = piezas_abril(datos, t)
    todas = abril | piezas
    tab = tabla(todas)
    filas, alfas = [], {}
    for b in ORDEN[1:]:
        a4, a5 = ajustar(tab, PREVIOS[b])
        alfas[b] = {"a4": a4.tolist(), "a5": a5.tolist(), "previos": list(PREVIOS[b])}
        p = todas[b]
        cand = aplicar(p, a4, a5)
        filas += [dict(f, alfa=alfas[b]) for f in v23.comparar(p["bloque"], p["p18"], cand, t_abril if b in abril else t)]
    a4, a5 = ajustar(tab, ORDEN[:6])
    dev = [f for f in filas if f["corte"] != ORDEN[1]]
    abr = [f for f in filas if f["corte"] == ORDEN[1] and f["tramo"] in ("horario CSV", "todas las horas")]
    resumen = {
        "tramos_desarrollo": len(dev), "desarrollo_aprobados": sum(map(v23.pasa, dev)),
        "delta_medio_desarrollo": float(np.mean([f["delta_skill"] for f in dev])),
        "delta_minimo_desarrollo": min(f["delta_skill"] for f in dev),
        "abril16_aprobado": all(v23.pasa(f, exigir_ic=True) for f in abr),
        "alfa_final": {"a4": a4.tolist(), "a5": a5.tolist()},
    }
    resumen["aprobado"] = resumen["tramos_desarrollo"] == 12 and resumen["desarrollo_aprobados"] == 12 and resumen["abril16_aprobado"]
    informe = {"protocolo": PROTOCOLO, "resumen": resumen, "alfas_rodantes": alfas, "detalle": filas,
               "skill_rejilla": {b: {f"{k[0]},{k[1]}": v.tolist() for k, v in d.items()} for b, d in tab.items()},
               "segundos": round(perf_counter() - inicio, 1),
               "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v18.ROOT, text=True).strip()}
    informe = json.loads(json.dumps(informe, default=lambda o: o.item()))
    v18._guardar_json(DESTINO / "resultados_v26.json", informe)
    print(json.dumps(resumen, indent=1))


if __name__ == "__main__":
    main()
