"""Combinador causal genérico (V27+): pesos por canal sobre todos los miembros en caché.

Cada miembro reemplaza la rama u4 o u5 de V18. Por bloque se calcula el efecto de cada miembro
pasando por el pipeline completo (mezcla + corrección V17), D_m = pred(miembro) − pred(V18), y la
predicción es V18 + Σ a_m[c]·D_m. Los pesos por canal se eligen en una rejilla con a ≥ 0 y
Σ a ≤ 1 por rama, maximizando el skill del horario CSV en los bloques previos (origen rodante).
El MSE de cada combinación sale de la forma cuadrática exacta en D_m, así que la rejilla es
instantánea. La evaluación final aplica los pesos con el pipeline exacto.

    python -m train.apilar --miembros u4geo u5ancha u5vect --nombre v27
"""
import argparse
import itertools
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np

from train import experimento_v18_bagging as v18
from train import experimento_v23 as v23
from train import experimento_v26_apilado as v26
from train.miembros import DESTINO as DESTINO_MIEMBROS

REJILLA = v26.REJILLA
SUMA_MAX = 1.0  # tope de Σ a por rama; --suma-max lo cambia
GRUPOS = 1  # grupos horarios UTC de igual tamaño; 1 = un peso por canal (V26)


def grupo(horas):
    return np.asarray(horas) // (24 // GRUPOS)
RAMA = {"u4geo": "u4", "u5ancha": "u5", "u5vect": "u5", "u5vapor": "u5"}


def mapa_miembro(nombre, pieza):
    if nombre in ("u4geo", "u5ancha"):
        return pieza[nombre]
    clave, rama = pieza["clave"], RAMA[nombre]
    semillas = (v18.semillas_rama(rama, clave[:10]) if clave.endswith("i")
                else v23.semillas_v18(clave, rama))
    mapas = []
    for s in semillas:
        with np.load(DESTINO_MIEMBROS / "cache" / f"{clave}-{nombre}-{s}.npz", allow_pickle=False) as a:
            mapas.append(a["pred"])
    return v18.media_semillas(mapas[0], mapas[1:])


def ramas_con(pieza, mapas, pesos):
    """U4/U5 con pesos por canal (forma (4,)) o por grupo horario y canal (forma (GRUPOS, 4))."""
    out = {"u4": pieza["u4"].copy(), "u5": pieza["u5"].copy()}
    g = grupo(pieza["bloque"]["horas"])
    for m, a in pesos.items():
        rama = RAMA[m]
        a = np.asarray(a, np.float32)
        a = a[g][:, None, :] if a.ndim == 2 else a
        out[rama] += a * (mapas[m] - pieza[rama])
    return out


def estadisticas(pieza, mapas):
    """Momentos del horario CSV para el MSE cuadrático por canal."""
    b = pieza["bloque"]
    m = b["horas"] % 3 == 0
    wrf, clima = b["y"][m], b["clima"][m]
    e0 = (pieza["p18"][m] - wrf).astype(np.float64)
    deltas = []
    for nombre in mapas:
        r = ramas_con(pieza, mapas, {nombre: np.ones(4)})
        deltas.append((pieza["prediccion"](r["u4"], r["u5"])[m] - pieza["p18"][m]).astype(np.float64))
    D = np.stack(deltas)  # (M, N, celdas, 4)
    if GRUPOS > 1:
        # Momentos por grupo normalizados por el total del bloque: Σ_g MSE_g = MSE del bloque.
        g, total = grupo(b["horas"][m]), D.shape[1] * D.shape[2]
        rmse0 = np.sqrt(np.mean(e0 ** 2, axis=(0, 1)))
        clima_b = np.sqrt(np.mean((clima - wrf) ** 2, axis=(0, 1), dtype=np.float64))
        return dict(
            c0=np.stack([np.sum(e0[g == k] ** 2, axis=(0, 1)) / total for k in range(GRUPOS)]),
            b=np.stack([np.sum(e0[None, g == k] * D[:, g == k], axis=(1, 2)) / total for k in range(GRUPOS)]),
            G=np.stack([np.einsum("inkc,jnkc->ijc", D[:, g == k], D[:, g == k]) / total for k in range(GRUPOS)]),
            peso=1.0 / (2.0 * rmse0 * clima_b))  # linealiza el skill alrededor de V18
    return dict(c0=np.mean(e0 ** 2, axis=(0, 1)), b=np.mean(e0[None] * D, axis=(1, 2)),
                G=np.einsum("inkc,jnkc->ijc", D, D) / (D.shape[1] * D.shape[2]),
                clima=np.sqrt(np.mean((clima - wrf) ** 2, axis=(0, 1), dtype=np.float64)))


def combinaciones(miembros):
    por_rama = {r: [m for m in miembros if RAMA[m] == r] for r in ("u4", "u5")}
    opciones = []
    for r, ms in por_rama.items():
        opciones.append([dict(zip(ms, valores)) for valores in itertools.product(REJILLA, repeat=len(ms))
                         if sum(valores) <= SUMA_MAX + 1e-9])
    return [a | b for a, b in itertools.product(*opciones)]


def skill(est, miembros, combo, c):
    a = np.array([combo[m] for m in miembros])
    mse = est["c0"][c] + 2 * a @ est["b"][:, c] + a @ est["G"][:, :, c] @ a
    return 1.0 - np.sqrt(max(mse, 0.0)) / est["clima"][c]


def mse_grupo(est, miembros, combo, k, c):
    a = np.array([combo[m] for m in miembros])
    return est["c0"][k, c] + 2 * a @ est["b"][k, :, c] + a @ est["G"][k, :, :, c] @ a


def ajustar(stats, miembros, bloques):
    if GRUPOS > 1:
        pesos = {m: np.zeros((GRUPOS, 4)) for m in miembros}
        if not bloques:
            return pesos
        combos = combinaciones(miembros)
        for k, c in itertools.product(range(GRUPOS), range(4)):
            mejor = min(combos, key=lambda q: (sum(stats[b]["peso"][c] * mse_grupo(stats[b], miembros, q, k, c)
                                                   for b in bloques), sum(q.values())))
            for m in miembros:
                pesos[m][k, c] = mejor[m]
        return pesos
    pesos = {m: np.zeros(4) for m in miembros}
    if not bloques:
        return pesos
    combos = combinaciones(miembros)
    for c in range(4):
        mejor = max(combos, key=lambda k: (sum(skill(stats[b], miembros, k, c) for b in bloques), -sum(k.values())))
        for m in miembros:
            pesos[m][c] = mejor[m]
    return pesos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--miembros", nargs="+", choices=sorted(RAMA), required=True)
    parser.add_argument("--nombre", required=True)
    parser.add_argument("--grupos", type=int, default=1, choices=(1, 2, 4, 8))
    parser.add_argument("--rejilla", type=float, nargs="+", help="valores de a por miembro (por defecto 0, .25, .5, .75, 1)")
    parser.add_argument("--suma-max", type=float, default=1.0, help="tope de Σ a por rama")
    args = parser.parse_args()
    global GRUPOS, REJILLA, SUMA_MAX
    GRUPOS = args.grupos
    REJILLA = tuple(args.rejilla) if args.rejilla else REJILLA
    SUMA_MAX = args.suma_max
    inicio, datos = perf_counter(), (v18.ROOT / "data").resolve()
    destino = v18.SALIDAS / f"experimentos_{args.nombre}_mps"
    destino.mkdir(parents=True, exist_ok=True)
    piezas, t = v26.piezas_desarrollo(datos)
    abril, t_abril = v26.piezas_abril(datos, t)
    todas = abril | piezas
    mapas = {b: {m: mapa_miembro(m, p) for m in args.miembros} for b, p in todas.items()}
    stats = {b: estadisticas(p, mapas[b]) for b, p in todas.items()}
    filas, rodantes = [], {}
    for b in v26.ORDEN[1:]:
        pesos = ajustar(stats, args.miembros, v26.PREVIOS[b])
        rodantes[b] = {m: a.tolist() for m, a in pesos.items()}
        p = todas[b]
        r = ramas_con(p, mapas[b], pesos)
        cand = p["prediccion"](r["u4"], r["u5"])
        filas += [dict(f, pesos=rodantes[b]) for f in
                  v23.comparar(p["bloque"], p["p18"], cand, t_abril if b in abril else t)]
    final = ajustar(stats, args.miembros, v26.ORDEN[:6])
    dev = [f for f in filas if f["corte"] != v26.ORDEN[1]]
    abr = [f for f in filas if f["corte"] == v26.ORDEN[1] and f["tramo"] in ("horario CSV", "todas las horas")]
    resumen = {
        "miembros": args.miembros, "tramos_desarrollo": len(dev),
        "desarrollo_aprobados": sum(map(v23.pasa, dev)),
        "delta_medio_desarrollo": float(np.mean([f["delta_skill"] for f in dev])),
        "delta_minimo_desarrollo": min(f["delta_skill"] for f in dev),
        "abril16_aprobado": all(v23.pasa(f, exigir_ic=True) for f in abr),
        "pesos_finales": {m: a.tolist() for m, a in final.items()},
    }
    resumen["aprobado"] = (resumen["tramos_desarrollo"] == 12 and resumen["desarrollo_aprobados"] == 12
                           and resumen["abril16_aprobado"])
    informe = {"protocolo": v26.PROTOCOLO | {"combinador": __doc__.split("\n\n")[0], "miembros": args.miembros,
                                    "grupos_horarios_utc": GRUPOS, "rejilla": list(REJILLA), "suma_max": SUMA_MAX},
               "resumen": resumen, "pesos_rodantes": rodantes, "detalle": filas,
               "segundos": round(perf_counter() - inicio, 1),
               "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v18.ROOT, text=True).strip()}
    informe = json.loads(json.dumps(informe, default=lambda o: o.item()))
    v18._guardar_json(destino / f"resultados_{args.nombre}.json", informe)
    print(json.dumps(resumen, indent=1))


if __name__ == "__main__":
    main()
