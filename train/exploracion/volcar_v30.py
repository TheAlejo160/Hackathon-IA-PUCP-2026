import numpy as np, os
from scipy.ndimage import gaussian_filter
from train import apilar as ap, experimento_v26_apilado as v26, experimento_v18_bagging as v18
datos = (v18.ROOT / "data").resolve()
piezas, t = v26.piezas_desarrollo(datos); abril, _ = v26.piezas_abril(datos, t); todas = abril | piezas
LAM = np.array([0, .25, .25, .25])
def suav(m):
    m = m.reshape(70, 35, 4); return np.stack([gaussian_filter(m[..., c], 2.0, mode="nearest") for c in range(4)], -1).reshape(2450, 4)
ap.GRUPOS = 2; mi = ["u4geo", "u5ancha", "u5vect"]
mapas = {b: {m: ap.mapa_miembro(m, p) for m in mi} for b, p in todas.items()}
stats = {b: ap.estadisticas(p, mapas[b]) for b, p in todas.items()}
cands, med = {}, {}
for b in v26.ORDEN:
    r = ap.ramas_con(todas[b], mapas[b], ap.ajustar(stats, mi, v26.PREVIOS[b]))
    cands[b] = todas[b]["prediccion"](r["u4"], r["u5"])
    res = (cands[b] - todas[b]["bloque"]["y"]).astype(np.float64); med[b] = (res.sum(0), len(res))
out = {}
for b in v26.ORDEN:
    prev = v26.PREVIOS[b]
    s = (LAM * suav(sum(med[p][0] for p in prev) / sum(med[p][1] for p in prev))).astype(np.float32) if prev else 0
    bl = todas[b]["bloque"]
    out[f"{b}_pred"] = (cands[b] - s).astype(np.float32); out[f"{b}_y"] = bl["y"].astype(np.float32)
    out[f"{b}_clima"] = bl["clima"].astype(np.float32); out[f"{b}_horas"] = np.asarray(bl["horas"])
    out[f"{b}_idx"] = np.asarray(bl["idx"])
out["orden"] = np.array(v26.ORDEN); 
for b in v26.ORDEN: out[f"{b}_previos"] = np.array(v26.PREVIOS[b], dtype="U10")
destino = v18.SALIDAS / "experimentos_v33_mps"; destino.mkdir(parents=True, exist_ok=True)
np.savez(destino / "v30_bloques.npz", **out)
print({b: out[f"{b}_pred"].shape for b in v26.ORDEN})
