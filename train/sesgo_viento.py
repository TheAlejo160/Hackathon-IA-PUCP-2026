"""V33: sesgo de U y V condicionado a la rapidez del viento predicha, sobre el CSV de V30.

Los candidatos causales de V30 por bloque (combinador V27g2 + sesgo suavizado, con bloques previos) se agrupan en
tramos por cuantiles de la rapidez predicha sqrt(U² + V²); en cada tramo se mide el residuo medio de U y V
(WRF − predicción) y se suma λ veces ese residuo. Desarrollo causal (6 bloques, score oficial): 20 tramos,
λ = 0,35 → U +0,000010 (4/6), V +0,000036 (5/6), total +0,000046 (5/6, mínimo −0,000113). La rejilla
(componente/rapidez × tramos {5, 10, 20} × λ {0,25; 0,35; 0,5; 0,75}) se eligió en esos bloques: es un
resultado de desarrollo, no una validación ciega. Para test, los tramos se ajustan con los siete bloques.
Uso: python -m train.sesgo_viento --bloques <npz de candidatos causales V30> [--tramos 20 --lam 0.35]
El npz lo genera train/exploracion/volcar_v30.py.
"""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from train import experimento_v18_bagging as v18


def tabla(bloques, d, tramos):
    rap = np.concatenate([np.hypot(d[f"{b}_pred"][..., 2], d[f"{b}_pred"][..., 3]).ravel() for b in bloques])
    bordes = np.quantile(rap, np.linspace(0, 1, tramos + 1)[1:-1])
    s, n = np.zeros((tramos, 2)), np.zeros(tramos)
    for b in bloques:
        p, y = d[f"{b}_pred"], d[f"{b}_y"]
        k = np.digitize(np.hypot(p[..., 2], p[..., 3]), bordes).ravel()
        r = (y[..., 2:4] - p[..., 2:4]).reshape(-1, 2).astype(np.float64)
        np.add.at(s, k, r); np.add.at(n, k, 1)
    return bordes, s / np.maximum(n, 1)[:, None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bloques", required=True)
    parser.add_argument("--tramos", type=int, default=20)
    parser.add_argument("--lam", type=float, default=0.35)
    parser.add_argument("--base", default="v30")
    parser.add_argument("--nombre", default="v33")
    args = parser.parse_args()
    d = np.load(args.bloques)
    bordes, T = tabla([str(b) for b in d["orden"]], d, args.tramos)
    base = pd.read_csv(v18.SALIDAS / f"candidato_{args.base}_mps" / f"submission_{args.base}.csv")
    k = np.digitize(np.hypot(base["U"].to_numpy(), base["V"].to_numpy()), bordes)
    base["U"] = (base["U"] + args.lam * T[k, 0]).round(3)
    base["V"] = (base["V"] + args.lam * T[k, 1]).round(3)
    muestra = pd.read_csv(v18.ROOT / "data" / "sample_submission.csv", usecols=["id"])
    assert len(base) == 646800 and (base["id"].to_numpy() == muestra["id"].to_numpy()).all()
    assert np.isfinite(base[["RH", "T", "U", "V"]].to_numpy()).all()
    salida = v18.SALIDAS / f"candidato_{args.nombre}_mps" / f"submission_{args.nombre}.csv"
    salida.parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(salida, index=False)
    sha = hashlib.sha256(salida.read_bytes()).hexdigest()
    (salida.parent / f"verificacion_{args.nombre}.json").write_text(json.dumps(
        {"csv_sha256": sha, "filas": len(base), "base": args.base, "tramos": args.tramos, "lambda": args.lam,
         "bordes_rapidez": bordes.tolist(), "sesgo_uv_por_tramo": T.tolist()}, indent=1))
    print(salida, "| SHA-256", sha)


if __name__ == "__main__":
    main()
