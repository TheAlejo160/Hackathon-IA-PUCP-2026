"""Entrena Cordillera v3, ensamble regional y espacial, con los datos oficiales."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from app.modelo import Grilla, ROOT, horas_utc, ventanas
from app.modelo_fourier import ModeloFourier
from app.modelo_hibrido import LAG, ModeloHibrido, nucleo, rasgos_regionales
from train.cnn_regional import ajustar_cnn
from train.entrenar import CORTE, SEMILLA, exportar_csv
from train.mejorar import CORTE_CONTROL, metricas


def ajustar_regional(x, h, y, train, dias):
    rx = rasgos_regionales(x[train])
    media, escala = rx.mean(0), rx.std((0, 1, 2, 3))
    normal = (((rx - media) / escala) * LAG[None, :, None, None, None]).reshape(len(train), -1)
    centro = normal.mean(0)
    normal -= centro
    _, ejes = np.linalg.eigh(normal.T @ normal)
    pca = ejes[:, -512:]
    referencias = normal @ pca
    normas = (referencias ** 2).sum(1)
    dist = (normas[:, None] + normas - 2 * referencias @ referencias.T).clip(0)
    escala_dist = np.median(dist)
    horas_ref = h[train].astype(np.float32) * np.float32(np.pi / 12)
    kernel = nucleo(referencias, horas_ref[:, None], referencias, normas, horas_ref, escala_dist)
    kernel.flat[::len(kernel) + 1] += .015 / np.exp(dias / 34).clip(.12)

    foco = train[dias >= -55]
    clima = np.stack([y[foco[h[foco] == k]].mean(0) for k in range(24)])
    objetivo = y[train] - clima[h[train]]
    esc_error = np.sqrt(np.mean(objetivo ** 2, axis=(0, 1)))
    y_norm = (objetivo / esc_error).reshape(len(train), -1)
    rng = np.random.default_rng(SEMILLA)
    q, _ = np.linalg.qr(y_norm @ rng.standard_normal((y_norm.shape[1], 192), dtype=np.float32))
    c = q.T @ y_norm
    sv, u = np.linalg.eigh(c @ c.T)
    base = (u[:, -160:].T @ c) / np.sqrt(sv[-160:, None])
    coeficientes = np.linalg.solve(kernel, y_norm @ base.T)
    return dict(media=media, escala=escala, centro=centro, pca=pca, referencias=referencias,
                normas=normas, escala_dist=escala_dist, horas_ref=horas_ref, clima=clima,
                esc_error=esc_error, base=base, coeficientes=coeficientes)


def entrenar(datos, destino):
    with np.load(datos / "static.npz", allow_pickle=False) as archivo:
        g = Grilla(archivo)
    with np.load(datos / "train.npz", allow_pickle=False) as archivo:
        t, gfs = archivo["times"], archivo["X"]
        y = archivo["Y"].reshape(len(t), g.dem.size, 4)
    h, x = horas_utc(t), ventanas(gfs, t)
    train = np.flatnonzero(t < CORTE)
    val = t >= CORTE
    fechas = np.array([f"{s[:4]}-{s[4:6]}-{s[6:8]}T{s[8:10]}" for s in t[train]], dtype="datetime64[h]")
    dias = ((fechas - np.datetime64("2024-06-16T00", "h")) / np.timedelta64(24, "h")).astype(np.float32)
    clima = np.stack([y[train[h[train] == k]].mean(0) for k in range(24)])
    reg = ajustar_regional(x, h, y, train, dias)
    print("Regresión regional ajustada", flush=True)
    cnn = ajustar_cnn(g, x, gfs, h, y, train, dias, clima)
    estado = {f"{n}_{k}": v for n, parte in (("reg", reg), ("cnn", cnn)) for k, v in parte.items()}
    modelo = ModeloHibrido(g, estado, "numpy")
    pronostico = modelo.predecir(x[val], t[val])
    with np.load(ROOT / "models" / "cordillera_v2.npz", allow_pickle=False) as archivo:
        v2 = ModeloFourier(dict(archivo))
    referencia = clima[h[val]]
    anterior = v2.predecir(x[val], t[val])
    ajuste = t[val] < CORTE_CONTROL
    for corte, m in (("ajuste", ajuste), ("control", ~ajuste), ("total", slice(None))):
        for version, p in (("v2", anterior), ("v3", pronostico)):
            score, error = metricas(p[m], y[val][m], referencia[m])
            print(f"{corte} | {version} | skill {score:.6f} | RMSE {error}", flush=True)

    destino.mkdir(parents=True, exist_ok=True)
    pesos = destino / "cordillera_v3.npz"
    np.savez_compressed(pesos, **estado)
    with np.load(datos / "test.npz", allow_pickle=False) as archivo:
        tiempos = archivo["times"]
        y_hat = modelo.predecir(ventanas(archivo["X"], tiempos), tiempos)
    csv = destino / "submission_v3.csv"
    exportar_csv(datos, csv, y_hat, tiempos, g.forma)
    for ruta in (pesos, csv):
        print(f"{ruta.name} | {ruta.stat().st_size:,} bytes | SHA-256 {hashlib.sha256(ruta.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=ROOT / "data")
    parser.add_argument("--destino", type=Path, default=ROOT / "salidas" / "candidato_v3")
    args = parser.parse_args()
    entrenar(args.datos, args.destino)
