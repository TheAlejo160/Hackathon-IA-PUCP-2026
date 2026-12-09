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
    parser.add_argument("--base", choices=("v27g2", "v26h"), default="v27g2",
                        help="v26h: corrige V26h con sus propios residuos y exporta con ModeloV17, como el visor")
    args = parser.parse_args()
    if args.sigma: SIGMA = np.array(args.sigma)
    if args.lam: LAM = np.array(args.lam)
    miembros = list(sg.MIEMBROS) if args.base == "v27g2" else ["u4geo", "u5ancha"]
    ap.GRUPOS = 2 if args.base == "v27g2" else 4
    datos = (v18.ROOT / "data").resolve()
    piezas, t = v26.piezas_desarrollo(datos)
    abril, _ = v26.piezas_abril(datos, t)
    todas = abril | piezas
    mapas = {b: {m: ap.mapa_miembro(m, p) for m in miembros} for b, p in todas.items()}
    stats = {b: ap.estadisticas(p, mapas[b]) for b, p in todas.items()}
    cands, medias = {}, {}
    for b in v26.ORDEN:
        r = ap.ramas_con(todas[b], mapas[b], ap.ajustar(stats, miembros, v26.PREVIOS[b]))
        cands[b] = todas[b]["prediccion"](r["u4"], r["u5"])
        res = (cands[b] - todas[b]["bloque"]["y"]).astype(np.float64)
        medias[b] = (res.sum(0), len(res))
    n = sum(medias[b][1] for b in v26.ORDEN)
    sesgo = suavizar(sum(medias[b][0] for b in v26.ORDEN) / n)
    # Desarrollo causal: sesgo de los bloques previos sin solape, Δ en score oficial por canal (horario CSV).
    den, filas = np.array([25.360, 2.0652, 2.6776, 2.0876]), []
    for b in v26.ORDEN[1:]:
        prev = v26.PREVIOS[b]
        s = LAM * suavizar(sum(medias[p][0] for p in prev) / sum(medias[p][1] for p in prev))
        bl = todas[b]["bloque"]; m = bl["horas"] % 3 == 0
        e0 = np.sqrt(np.mean((cands[b][m] - bl["y"][m]) ** 2, axis=(0, 1)))
        e1 = np.sqrt(np.mean((cands[b][m] - s.astype(np.float32) - bl["y"][m]) ** 2, axis=(0, 1)))
        filas.append(((e0 - e1) / den / 4).tolist())
    filas = np.array(filas)
    desarrollo = {"delta_por_canal": filas.mean(0).tolist(), "bloques_ganados": (filas > 0).sum(0).tolist(),
                  "delta_total_medio": float(filas.sum(1).mean()), "bloques_total_ganados": int((filas.sum(1) > 0).sum())}
    print(json.dumps(desarrollo))

    salida = v18.SALIDAS / f"candidato_{args.nombre}_mps" / f"submission_{args.nombre}.csv"
    salida.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(salida.parent / f"sesgo_{args.nombre}.npz", sesgo=sesgo.astype(np.float32), lam=LAM, sigma=SIGMA)
    if args.base == "v26h":
        from app.modelo_v17 import ModeloV17
        from train import exportar_v23
        alfas = json.loads((v18.SALIDAS / "candidato_v26h_mps" / "verificacion_v26h.json").read_text())["alfas"]
        modelo = ModeloV17.desde_v26({k: alfas[k] for k in ("a4", "a5")})
        modelo.sesgo = (LAM * sesgo).reshape(70, 35, 4).astype(np.float32)
        x, tiempos = exportar_v23.cargar_test(datos)
        exportar_v23._predecir_csv(modelo, datos, salida, x, tiempos)
        base = pd.read_csv(salida)
    else:
        base = pd.read_csv(v18.SALIDAS / "candidato_v27g2_mps" / "submission_v27g2.csv")
    partes = base["id"].str.split("_", expand=True)
    pix = partes[1].astype(int).to_numpy() * 35 + partes[2].astype(int).to_numpy()
    if args.base == "v27g2":
        for c, var in enumerate(("RH", "T", "U", "V")):
            base[var] = base[var].to_numpy() - LAM[c] * sesgo[pix, c]
    base["RH"] = base["RH"].clip(0, 100)
    base[["RH", "T", "U", "V"]] = base[["RH", "T", "U", "V"]].round(3)
    muestra = pd.read_csv(datos / "sample_submission.csv", usecols=["id"])
    assert len(base) == 646800 and (base["id"].to_numpy() == muestra["id"].to_numpy()).all()
    assert np.isfinite(base[["RH", "T", "U", "V"]].to_numpy()).all()
    base.to_csv(salida, index=False)
    sha = hashlib.sha256(salida.read_bytes()).hexdigest()
    (salida.parent / f"verificacion_{args.nombre}.json").write_text(json.dumps(
        {"csv_sha256": sha, "filas": len(base), "ids_exactos": True, "finitos": True, "sigma": SIGMA.tolist(),
         "lambda": LAM.tolist(), "base": args.base, "horas_sesgo": n, "desarrollo": desarrollo}, indent=1))
    print(salida, "| SHA-256", sha)


if __name__ == "__main__":
    main()
