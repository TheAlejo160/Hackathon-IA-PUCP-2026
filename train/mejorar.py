"""Entrena el candidato Cordillera v2 con los cuatro archivos oficiales."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from app.modelo import PESOS, ROOT, Grilla, horas_utc, ventanas
from app.modelo_fourier import ModeloFourier, caracteristicas, entradas
from train.entrenar import CORTE, SEMILLA, VARIABLES, exportar_csv, predecir

CORTE_CONTROL = "2024062300"
CORTE_ESTACIONAL = "2024041600"


def metricas(est, y, ref):
    rmse = np.sqrt(np.mean((est - y) ** 2, axis=(0, 1), dtype=np.float64))
    clima = np.sqrt(np.mean((ref - y) ** 2, axis=(0, 1), dtype=np.float64))
    return float(1 - (rmse / clima).mean()), dict(zip(VARIABLES, map(float, rmse.round(5))))


def ajustar(datos, destino):
    with np.load(datos / "static.npz", allow_pickle=False) as f:
        grilla = Grilla(f)
    with np.load(datos / "train.npz", allow_pickle=False) as f:
        t, gfs, y = f["times"], f["X"], f["Y"].reshape(-1, grilla.dem.size, 4)
    h = horas_utc(t)
    train = t < CORTE
    val = ~train
    ajuste = t[val] < CORTE_CONTROL
    clima = np.stack([y[train & (h == i)].mean(0) for i in range(24)])
    clima_gfs = np.stack([gfs[train & (h == i)].mean(0) for i in range(24)])
    desv = gfs[train].std((0, 1, 2))
    diferencia = y[train] - clima[h[train]]
    escala = np.sqrt((diferencia ** 2).mean((0, 1)))
    d = (diferencia / escala).reshape(train.sum(), -1)

    # Aproxima los modos espaciales WRF con un SVD aleatorizado de rango bajo.
    rng = np.random.default_rng(SEMILLA)
    q, _ = np.linalg.qr(d @ rng.standard_normal((d.shape[1], 160), dtype=np.float32))
    c = q.T @ d
    autovalor, u = np.linalg.eigh(c @ c.T)
    base = (u[:, -128:].T @ c) / np.sqrt(autovalor[-128:, None])
    objetivo = d @ base.T

    x = ventanas(gfs, t)
    xf = entradas(x, h, clima_gfs, desv)
    xt = xf[train]
    norma = (xt ** 2).sum(1)
    distancias = (norma[:, None] + norma - 2 * xt @ xt.T).clip(0)
    centro = xt.mean(0)
    xt -= centro
    _, direcciones = np.linalg.eigh(xt.T @ xt)
    proyeccion = direcciones[:, -256:] * np.sqrt(np.float32(0.12) / np.median(distancias))
    frecuencia = np.random.default_rng(SEMILLA).standard_normal((258, 1536), dtype=np.float32)
    phi = caracteristicas(xf[train], h[train], centro, proyeccion, frecuencia)
    peso = np.sqrt(np.where(t[train] >= CORTE_ESTACIONAL, 4., 1.).astype(np.float32))
    ponderada = phi * peso[:, None]
    normal = ponderada.T @ ponderada
    normal.flat[::normal.shape[0] + 1] += 0.25
    coeficientes = np.linalg.solve(normal, ponderada.T @ (objetivo * peso[:, None]))
    estado = {
        "clima": clima, "clima_gfs": clima_gfs, "escala_gfs": desv, "escala": escala,
        "centro": centro, "proyeccion": proyeccion, "frecuencia": frecuencia,
        "coeficientes": coeficientes, "base": base,
    }
    modelo = ModeloFourier(estado)
    candidato = modelo.predecir(x[val], t[val])
    with np.load(PESOS, allow_pickle=False) as f:
        baseline = predecir(grilla, dict(f), x[val], h[val])
    ref = clima[h[val]]
    for nombre, tramo in (("ajuste 16–22 junio", ajuste), ("control 23–30 junio", ~ajuste),
                          ("validación total", slice(None))):
        for perfil, estimacion in (("base público", baseline), ("v2", candidato)):
            score, rmse = metricas(estimacion[tramo], y[val][tramo], ref[tramo])
            print(f"{nombre} | {perfil} | skill {score:.6f} | RMSE {rmse}", flush=True)
    destino.mkdir(parents=True, exist_ok=True)
    pesos = destino / "cordillera_v2.npz"
    np.savez_compressed(pesos, **estado)
    with np.load(datos / "test.npz", allow_pickle=False) as f:
        tiempos = f["times"]
        pred = modelo.predecir(ventanas(f["X"], tiempos), tiempos)
    csv = destino / "submission_v2.csv"
    exportar_csv(datos, csv, pred, tiempos, grilla.forma)
    for archivo in (csv, pesos):
        print(f"{archivo.name} | {archivo.stat().st_size:,} bytes | SHA-256 {hashlib.sha256(archivo.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=ROOT / "data")
    parser.add_argument("--destino", type=Path, default=ROOT / "salidas" / "candidato_v2")
    args = parser.parse_args()
    ajustar(args.datos, args.destino)
