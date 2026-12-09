import numpy as np, json
from scipy.ndimage import gaussian_filter
from train import apilar as ap, experimento_v26_apilado as v26, experimento_v18_bagging as v18
datos = (v18.ROOT / "data").resolve()
piezas, t = v26.piezas_desarrollo(datos); abril, _ = v26.piezas_abril(datos, t); todas = abril | piezas
LAM = np.array([0, .25, .25, .25]); DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
def suav(m):
    m = m.reshape(70, 35, 4); return np.stack([gaussian_filter(m[..., c], 2.0, mode="nearest") for c in range(4)], -1).reshape(2450, 4)
def corregidos(miembros, grupos):
    ap.GRUPOS = grupos
    mapas = {b: {m: ap.mapa_miembro(m, p) for m in miembros} for b, p in todas.items()}
    stats = {b: ap.estadisticas(p, mapas[b]) for b, p in todas.items()}
    cands, med = {}, {}
    for b in v26.ORDEN:
        r = ap.ramas_con(todas[b], mapas[b], ap.ajustar(stats, miembros, v26.PREVIOS[b]))
        cands[b] = todas[b]["prediccion"](r["u4"], r["u5"])
        res = (cands[b] - todas[b]["bloque"]["y"]).astype(np.float64); med[b] = (res.sum(0), len(res))
    out = {}
    for b in v26.ORDEN[1:]:
        prev = v26.PREVIOS[b]
        s = LAM * suav(sum(med[p][0] for p in prev) / sum(med[p][1] for p in prev))
        out[b] = cands[b] - s.astype(np.float32)
    return out
A = corregidos(["u4geo", "u5ancha", "u5vect"], 2)   # V30 causal
B = corregidos(["u4geo", "u5ancha"], 4)             # V32 causal
for w in (0.0, 0.25, 0.5, 0.75, 1.0):
    f = []
    for b in v26.ORDEN[1:]:
        bl = todas[b]["bloque"]; m = bl["horas"] % 3 == 0
        e0 = np.sqrt(np.mean((A[b][m] - bl["y"][m]) ** 2, axis=(0, 1)))
        e1 = np.sqrt(np.mean(((1 - w) * A[b][m] + w * B[b][m] - bl["y"][m]) ** 2, axis=(0, 1)))
        f.append((e0 - e1) / DEN / 4)
    f = np.array(f)
    print(f"w_V32={w}: " + " ".join(f"{v} {f[:,c].mean():+.6f}({int((f[:,c]>0).sum())}/6)" for c, v in enumerate("RH T U V".split())) + f" | total {f.sum(1).mean():+.6f} ({int((f.sum(1)>0).sum())}/6)", flush=True)
