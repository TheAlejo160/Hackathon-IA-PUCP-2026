"""Corrección causal de sesgo por celda (y opcionalmente por hora UTC) y canal sobre el combinador V27g2.

Para cada bloque, el sesgo es la media del residuo (predicción − WRF) de los bloques previos sin solape, con la
predicción rodante del combinador de esos bloques. Se resta λ·sesgo con λ por canal en {0, .25, .5, .75, 1},
elegido maximizando el skill del horario CSV en los bloques previos con su propio sesgo causal. Se evalúa con el
mismo gate de V23. El CSV final resta λ·sesgo (aprendido con los siete bloques) al CSV de V27g2.

Uso: python -m train.sesgo --variante hora|celda --nombre v29
"""
import argparse
import hashlib
import json
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd

from train import apilar as ap
from train import experimento_v23 as v23
from train import experimento_v26_apilado as v26
from train import experimento_v18_bagging as v18

MIEMBROS = ("u4geo", "u5ancha", "u5vect")
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def indice_hora(horas, variante):
    return np.asarray(horas) % 24 if variante == "hora" else np.zeros(len(horas), int)


def sumas_residuo(bloque, cand, variante):
    k = indice_hora(bloque["horas"], variante)
    n = 24 if variante == "hora" else 1
    r = (cand - bloque["y"]).astype(np.float64)
    suma = np.zeros((n,) + r.shape[1:])
    np.add.at(suma, k, r)
    return suma, np.bincount(k, minlength=n).astype(np.float64)


def sesgo_de(sumas, bloques):
    if not bloques:
        return None
    s = sum(sumas[b][0] for b in bloques)
    c = sum(sumas[b][1] for b in bloques)
    return np.where(c[:, None, None] > 0, s / np.maximum(c, 1)[:, None, None], 0.0)


def skill_csv(bloque, pred, c):
    m = bloque["horas"] % 3 == 0
    rmse = np.sqrt(np.mean((pred[m, :, c] - bloque["y"][m, :, c]) ** 2))
    clima = np.sqrt(np.mean((bloque["clima"][m, :, c] - bloque["y"][m, :, c]) ** 2))
    return 1.0 - rmse / clima


def corregido(bloque, cand, sesgo, lam, variante):
    if sesgo is None:
        return cand
    k = indice_hora(bloque["horas"], variante)
    return cand - np.asarray(lam, np.float32) * sesgo[k].astype(np.float32)


def elegir_lambda(bloques, todas, cands, sesgos, variante):
    lam = np.zeros(4)
    utiles = [p for p in bloques if sesgos[p] is not None]
    if not utiles:
        return lam
    for c in range(4):
        lam[c] = max(LAMBDAS, key=lambda l: (sum(skill_csv(todas[p]["bloque"],
                                                          corregido(todas[p]["bloque"], cands[p], sesgos[p], np.eye(4)[c] * l, variante), c)
                                                 for p in utiles), -l))
    return lam


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variante", choices=("hora", "celda"), required=True)
    parser.add_argument("--nombre", required=True)
    parser.add_argument("--base", default="v27g2", help="experimento cuyo CSV se corrige")
    args = parser.parse_args()
    ap.GRUPOS = 2
    inicio, datos = perf_counter(), (v18.ROOT / "data").resolve()
    destino = v18.SALIDAS / f"experimentos_{args.nombre}_mps"
    destino.mkdir(parents=True, exist_ok=True)
    piezas, t = v26.piezas_desarrollo(datos)
    abril, t_abril = v26.piezas_abril(datos, t)
    todas = abril | piezas
    mapas = {b: {m: ap.mapa_miembro(m, p) for m in MIEMBROS} for b, p in todas.items()}
    stats = {b: ap.estadisticas(p, mapas[b]) for b, p in todas.items()}

    cands = {}
    for b in v26.ORDEN:
        pesos = ap.ajustar(stats, list(MIEMBROS), v26.PREVIOS[b])
        r = ap.ramas_con(todas[b], mapas[b], pesos)
        cands[b] = todas[b]["prediccion"](r["u4"], r["u5"])
    sumas = {b: sumas_residuo(todas[b]["bloque"], cands[b], args.variante) for b in v26.ORDEN}
    sesgos = {b: sesgo_de(sumas, v26.PREVIOS[b]) for b in v26.ORDEN}

    filas, lambdas = [], {}
    for b in v26.ORDEN[1:]:
        lam = elegir_lambda(v26.PREVIOS[b], todas, cands, sesgos, args.variante)
        lambdas[b] = lam.tolist()
        p = todas[b]
        final = corregido(p["bloque"], cands[b], sesgos[b], lam, args.variante)
        filas += [dict(f, lambda_=lambdas[b]) for f in
                  v23.comparar(p["bloque"], p["p18"], final, t_abril if b in abril else t)]

    dev = [f for f in filas if f["corte"] != v26.ORDEN[1]]
    abr = [f for f in filas if f["corte"] == v26.ORDEN[1] and f["tramo"] in ("horario CSV", "todas las horas")]
    lam_final = elegir_lambda(v26.ORDEN, todas, cands, sesgos, args.variante)
    sesgo_final = sesgo_de(sumas, v26.ORDEN)
    resumen = {
        "base": args.base, "variante": args.variante, "tramos_desarrollo": len(dev),
        "desarrollo_aprobados": sum(map(v23.pasa, dev)),
        "delta_medio_desarrollo": float(np.mean([f["delta_skill"] for f in dev])),
        "delta_minimo_desarrollo": min(f["delta_skill"] for f in dev),
        "abril16_aprobado": all(v23.pasa(f, exigir_ic=True) for f in abr),
        "lambda_final": lam_final.tolist(),
    }
    resumen["aprobado"] = (resumen["tramos_desarrollo"] == 12 and resumen["desarrollo_aprobados"] == 12
                           and resumen["abril16_aprobado"])
    informe = {"protocolo": v26.PROTOCOLO | {"correccion": __doc__.split("\n\n")[0], "miembros": list(MIEMBROS),
                                             "grupos_horarios_utc": 2, "lambdas": list(LAMBDAS)},
               "resumen": resumen, "lambdas_rodantes": lambdas, "detalle": filas,
               "segundos": round(perf_counter() - inicio, 1), "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v18.ROOT, text=True).strip()}
    informe = json.loads(json.dumps(informe, default=lambda o: o.item()))
    (destino / f"resultados_{args.nombre}.json").write_text(json.dumps(informe, indent=1, ensure_ascii=False))
    np.savez_compressed(destino / "sesgo_final.npz", sesgo=sesgo_final.astype(np.float32), lam=lam_final)
    print(json.dumps(resumen, indent=1))

    # CSV: siempre se genera; corrige el CSV de la base con el sesgo de los siete bloques.
    base = pd.read_csv(v18.SALIDAS / f"candidato_{args.base}_mps" / f"submission_{args.base}.csv")
    partes = base["id"].str.split("_", expand=True)
    hora = partes[0].str[-2:].astype(int).to_numpy()
    k = indice_hora(hora, args.variante)
    pix = partes[1].astype(int).to_numpy() * 35 + partes[2].astype(int).to_numpy()
    for c, var in enumerate(("RH", "T", "U", "V")):
        base[var] = base[var].to_numpy() - lam_final[c] * sesgo_final[k, pix, c]
    base["RH"] = base["RH"].clip(0, 100)
    base[["RH", "T", "U", "V"]] = base[["RH", "T", "U", "V"]].round(3)
    muestra = pd.read_csv(datos / "sample_submission.csv", usecols=["id"])
    assert len(base) == 646800 and (base["id"].to_numpy() == muestra["id"].to_numpy()).all()
    assert np.isfinite(base[["RH", "T", "U", "V"]].to_numpy()).all()
    salida = v18.SALIDAS / f"candidato_{args.nombre}_mps" / f"submission_{args.nombre}.csv"
    salida.parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(salida, index=False)
    sha = hashlib.sha256(salida.read_bytes()).hexdigest()
    (salida.parent / f"verificacion_{args.nombre}.json").write_text(json.dumps(
        {"csv_sha256": sha, "filas": len(base), "ids_exactos": True, "finitos": True, "resumen_gate": resumen}, indent=1))
    print(salida, "| SHA-256", sha)


if __name__ == "__main__":
    main()
