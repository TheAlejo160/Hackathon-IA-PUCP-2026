import numpy as np, sys
d = np.load(sys.argv[1]); orden = [str(b) for b in d["orden"]]
DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
B = {b: dict(p=d[f"{b}_pred"], y=d[f"{b}_y"], h=d[f"{b}_horas"], prev=[str(x) for x in d[f"{b}_previos"]]) for b in orden}
def key(p, c, modo):  # variable de condicionamiento
    return p[..., c] if modo == "comp" else np.hypot(p[..., 2], p[..., 3])
def ajustar(prev, c, nb, modo):
    k = np.concatenate([key(B[q]["p"], c, modo).ravel() for q in prev])
    e = np.quantile(k, np.linspace(0, 1, nb + 1)[1:-1])
    s = np.zeros(nb); n = np.zeros(nb)
    for q in prev:
        kk = np.digitize(key(B[q]["p"], c, modo), e).ravel(); r = (B[q]["y"][..., c] - B[q]["p"][..., c]).ravel().astype(np.float64)
        np.add.at(s, kk, r); np.add.at(n, kk, 1)
    return e, s / np.maximum(n, 1)
for modo in ("comp", "rapidez"):
    for nb in (5, 10, 20):
        for lam in (0.25, 0.35, 0.5, 0.75):
            f = []
            for b in orden[1:]:
                x = B[b]; m = x["h"] % 3 == 0; dd = []
                for c in (2, 3):
                    e, T = ajustar(x["prev"], c, nb, modo); p = x["p"][m]
                    new = p[..., c] + lam * T[np.digitize(key(p, c, modo), e)]; y = x["y"][m][..., c]
                    dd.append((np.sqrt(np.mean((p[..., c] - y) ** 2)) - np.sqrt(np.mean((new - y) ** 2))) / DEN[c] / 4)
                f.append(dd)
            f = np.array(f); tot = f.sum(1)
            print(f"{modo:7s} bins={nb:2d} λ={lam}: U {f[:,0].mean():+.6f}({int((f[:,0]>0).sum())}/6) V {f[:,1].mean():+.6f}({int((f[:,1]>0).sum())}/6) | U+V {tot.mean():+.6f} ({int((tot>0).sum())}/6, min {tot.min():+.6f})", flush=True)
