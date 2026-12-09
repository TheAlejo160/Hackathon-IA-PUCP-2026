"""V30: corrección causal de sesgo por celda, suavizada en el espacio, sobre el CSV de V27g2.

El sesgo de cada celda es la media del residuo (combinador V27g2 − WRF) en los bloques causales; se suaviza con
un filtro gaussiano (σ = 2 celdas) por canal y se resta λ·sesgo con λ = [0, 0.25, 0.25, 0.25] (RH, T, U, V).
σ y λ se eligieron en una rejilla sobre los seis bloques de desarrollo (σ ∈ {0, 1, 2}, λ ∈ {0.25, 0.5, 1},
modos celda/encogido/día-noche); es un resultado de desarrollo, no una validación ciega. El CSV final usa el
sesgo de los siete bloques. Uso: python -m train.sesgo_suave
"""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from train import apilar as ap
from train import experimento_v18_bagging as v18
from train import experimento_v26_apilado as v26
from train import sesgo as sg

SIGMA, LAM = np.array([2.0, 2.0, 2.0, 2.0]), np.array([0.0, 0.25, 0.25, 0.25])  # V30; --sigma/--lam por canal


def suavizar(mapa):
    m = mapa.reshape(70, 35, 4)
    return np.stack([gaussian_filter(m[..., c], SIGMA[c], mode="nearest") for c in range(4)], -1).reshape(2450, 4)


def main():
    global SIGMA, LAM
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sigma", type=float, nargs=4, help="σ por canal RH T U V")
    parser.add_argument("--lam", type=float, nargs=4, help="λ por canal RH T U V")
    parser.add_argument("--nombre", default="v30")
    args = parser.parse_args()
    if args.sigma: SIGMA = np.array(args.sigma)
    if args.lam: LAM = np.array(args.lam)
    ap.GRUPOS = 2
    datos = (v18.ROOT / "data").resolve()
    piezas, t = v26.piezas_desarrollo(datos)
    abril, _ = v26.piezas_abril(datos, t)
    todas = abril | piezas
    mapas = {b: {m: ap.mapa_miembro(m, p) for m in sg.MIEMBROS} for b, p in todas.items()}
    stats = {b: ap.estadisticas(p, mapas[b]) for b, p in todas.items()}
    suma, n = np.zeros((2450, 4)), 0
    for b in v26.ORDEN:
        r = ap.ramas_con(todas[b], mapas[b], ap.ajustar(stats, list(sg.MIEMBROS), v26.PREVIOS[b]))
        res = (todas[b]["prediccion"](r["u4"], r["u5"]) - todas[b]["bloque"]["y"]).astype(np.float64)
        suma += res.sum(0); n += len(res)
    sesgo = suavizar(suma / n)

    base = pd.read_csv(v18.SALIDAS / "candidato_v27g2_mps" / "submission_v27g2.csv")
    partes = base["id"].str.split("_", expand=True)
    pix = partes[1].astype(int).to_numpy() * 35 + partes[2].astype(int).to_numpy()
    for c, var in enumerate(("RH", "T", "U", "V")):
        base[var] = base[var].to_numpy() - LAM[c] * sesgo[pix, c]
    base["RH"] = base["RH"].clip(0, 100)
    base[["RH", "T", "U", "V"]] = base[["RH", "T", "U", "V"]].round(3)
    muestra = pd.read_csv(datos / "sample_submission.csv", usecols=["id"])
    assert len(base) == 646800 and (base["id"].to_numpy() == muestra["id"].to_numpy()).all()
    assert np.isfinite(base[["RH", "T", "U", "V"]].to_numpy()).all()
    salida = v18.SALIDAS / f"candidato_{args.nombre}_mps" / f"submission_{args.nombre}.csv"
    salida.parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(salida, index=False)
    sha = hashlib.sha256(salida.read_bytes()).hexdigest()
    np.savez_compressed(salida.parent / f"sesgo_{args.nombre}.npz", sesgo=sesgo.astype(np.float32), lam=LAM, sigma=SIGMA)
    (salida.parent / f"verificacion_{args.nombre}.json").write_text(json.dumps(
        {"csv_sha256": sha, "filas": len(base), "ids_exactos": True, "finitos": True, "sigma": SIGMA.tolist(),
         "lambda": LAM.tolist(), "base": "v27g2", "horas_sesgo": n}, indent=1))
    print(salida, "| SHA-256", sha)


if __name__ == "__main__":
    main()
