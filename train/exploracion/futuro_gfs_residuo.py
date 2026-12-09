import numpy as np, pandas as pd, os, pickle
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from train import apilar as ap, experimento_v26_apilado as v26, experimento_v18_bagging as v18
datos = (v18.ROOT / "data").resolve()
st = np.load(datos / "static.npz"); tr = np.load(datos / "train.npz"); te = np.load(datos / "test.npz")
glat, glon, wlat, wlon = st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"]
LA, LO = np.meshgrid(wlat, wlon, indexing="ij"); pts = np.stack([LA.ravel(), LO.ravel()], -1)
dem = st["dem"].ravel().astype(np.float64); z = (dem - dem.mean()) / dem.std()
la = (LA.ravel() - LA.mean()) / LA.std(); lo = (LO.ravel() - LO.mean()) / LO.std()
def interp(X):  # (N,17,13,4) -> (N,2450,4); GFS fila 0 = norte
    Xa = X[:, ::-1]; out = np.empty((len(X), 2450, 4), np.float32)
    for c in range(4):
        f = RegularGridInterpolator((glat[::-1], glon), np.moveaxis(Xa[..., c], 0, -1))
        out[..., c] = f(pts).T
    return out
def deltas(X, times):
    G = interp(X); ts = pd.to_datetime(times.astype(str), format="%Y%m%d%H"); pos = {k: i for i, k in enumerate(ts)}
    D = np.zeros((len(X), 2450, 8), np.float32)
    for i, k in enumerate(ts):
        for j, h in enumerate((1, 2)):
            q = pos.get(k + pd.Timedelta(hours=h))
            if q is None and h == 2: q = pos.get(k + pd.Timedelta(hours=1))
            if q is not None: D[i, :, 4*j:4*j+4] = G[q] - G[i]
    return D
Dtr = deltas(tr["X"], tr["times"]); Dte = deltas(te["X"], te["times"])
PRE = {"G": [np.ones(2450), z], "L": [np.ones(2450), z, la, lo]}
def feats(D, var):
    return np.concatenate([D * m[None, :, None].astype(np.float32) for m in PRE[var]], -1)  # (n,2450,8k)
piezas, t = v26.piezas_desarrollo(datos); abril, _ = v26.piezas_abril(datos, t); todas = abril | piezas
LAM = np.array([0, .25, .25, .25]); DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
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
def corr_sesgo(b, prev): return cands[b] - (LAM * suav(sum(med[p][0] for p in prev) / sum(med[p][1] for p in prev))).astype(np.float32)
A = {b: corr_sesgo(b, v26.PREVIOS[b]) for b in v26.ORDEN[1:]}
A_full = {b: corr_sesgo(b, v26.ORDEN) for b in v26.ORDEN}  # para el ajuste final
print("bloques idx ok:", all(len(todas[b]["bloque"]["idx"]) == len(cands[b]) for b in v26.ORDEN), flush=True)
def normal_eq(b, var, base):
    F = feats(Dtr[todas[b]["bloque"]["idx"]], var).reshape(-1, 8 * len(PRE[var])).astype(np.float64)
    R = (todas[b]["bloque"]["y"] - base[b]).reshape(-1, 4).astype(np.float64)
    return F.T @ F, F.T @ R, len(F)
res = {}
for var in ("G", "L"):
    # residuos causales para ajustar: base con sesgo de los bloques previos de cada bloque de ajuste (A_full aproxima; usa cands sin fuga del bloque evaluado)
    NE = {b: normal_eq(b, var, A_full) for b in v26.ORDEN}
    for alfa in (1e2, 1e4, 1e6):
        f = []
        for b in v26.ORDEN[1:]:
            prev = v26.PREVIOS[b]
            XtX = sum(NE[p][0] for p in prev); XtR = sum(NE[p][1] for p in prev); n = sum(NE[p][2] for p in prev)
            beta = np.linalg.solve(XtX / n + alfa / n * np.eye(len(XtX)), XtR / n)
            bl = todas[b]["bloque"]; m = bl["horas"] % 3 == 0
            F = feats(Dtr[bl["idx"]][m], var).reshape(-1, len(XtX))
            pred = A[b][m] + (F @ beta).reshape(m.sum(), 2450, 4).astype(np.float32)
            e0 = np.sqrt(np.mean((A[b][m] - bl["y"][m]) ** 2, axis=(0, 1))); e1 = np.sqrt(np.mean((pred - bl["y"][m]) ** 2, axis=(0, 1)))
            f.append((e0 - e1) / DEN / 4)
        f = np.array(f); res[(var, alfa)] = f
        print(f"{var} α={alfa:g}: " + " ".join(f"{v} {f[:,c].mean():+.6f}({int((f[:,c]>0).sum())}/6)" for c, v in enumerate("RH T U V".split())) + f" | total {f.sum(1).mean():+.6f} ({int((f.sum(1)>0).sum())}/6) min {f.sum(1).min():+.6f}", flush=True)
pickle.dump(dict(res=res), open(os.environ["S"] + "/futuro_res.pkl", "wb"))
np.savez(os.environ["S"] + "/futuro_cache.npz", Dte=Dte)
