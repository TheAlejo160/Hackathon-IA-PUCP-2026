"""Ajusta cuatro expertos regionales y una CNN usando los datos oficiales."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from app.modelo import Grilla, ROOT, horas_utc, ventanas
from app.modelo_hibrido import ModeloHibrido, afinidad, distancia_normalizada
from train.cnn_regional import ajustar_cnn
from train.entrenar import CORTE, exportar_csv
from train.mejorar import CORTE_CONTROL, metricas
from train.repuntar import ajustar_regional

CENTROS = ((-8.3, -78.3), (-8.3, -77.3), (-10.1, -78.3), (-10.1, -77.3))


def ajustar_sectores(reg, grilla, lat_gfs, lon_gfs, h, y, train, dias):
    lat, lon = np.meshgrid(grilla.lats, grilla.lons, indexing="ij")
    lat_g, lon_g = np.meshgrid(lat_gfs[2:14], lon_gfs[2:11], indexing="ij")
    z = reg["referencias"]
    sinoptica = distancia_normalizada(z, z, reg["normas"], reg["escala_dist"])
    objetivo = ((y[train] - reg["clima"][h[train]]) / reg["esc_error"]).reshape(len(train), -1)
    objetivo = objetivo @ reg["base"].T
    prior = .015 / np.exp(dias / 34).clip(.12)
    pca = reg["pca"]
    proyecciones, escalas, coefs, mezcla = [], [], [], []
    for a, b in CENTROS:
        peso = np.exp(-.5 * ((lat_g - a) ** 2 + (lon_g - b) ** 2) / .6 ** 2).astype(np.float32)
        mascara = np.broadcast_to(peso[None, :, :, None], reg["media"].shape).reshape(-1)
        autovalores, ejes = np.linalg.eigh(pca.T @ (pca * mascara[:, None] ** 2))
        proy = ejes[:, -160:] * np.sqrt(autovalores[-160:].clip(0))
        locales = z @ proy
        normas = np.sum(locales ** 2, axis=1)
        dist = distancia_normalizada(locales, locales, normas, 1)
        escala = np.median(dist)
        d = .2 * sinoptica + .8 * (dist / escala)
        horas = reg["horas_ref"]
        k = afinidad(d, horas[:, None], horas)
        k.flat[::len(k) + 1] += prior
        proyecciones.append(proy)
        escalas.append(escala)
        coefs.append(np.linalg.solve(k, objetivo))
        mezcla.append(np.exp(-((lat - a) ** 2 + .8 * (lon - b) ** 2).ravel() / .6 ** 2))
    pesos = np.stack(mezcla).astype(np.float32)
    pesos /= pesos.sum(axis=0)
    return dict(proyecciones=np.stack(proyecciones), escalas=np.array(escalas),
                coeficientes=np.stack(coefs), mezcla=pesos)


def ajustar(datos, corte, fin, destino=None):
    with np.load(datos / "static.npz", allow_pickle=False) as archivo:
        grilla = Grilla(archivo)
        glat, glon = archivo["gfs_lats"], archivo["gfs_lons"]
    with np.load(datos / "train.npz", allow_pickle=False) as archivo:
        t, gfs = archivo["times"], archivo["X"]
        y = archivo["Y"].reshape(len(t), grilla.dem.size, 4)
    h, x = horas_utc(t), ventanas(gfs, t)
    train = np.flatnonzero(t < corte)
    val = (t >= corte) & (t < fin)
    fechas = np.array([f"{s[:4]}-{s[4:6]}-{s[6:8]}T{s[8:10]}" for s in t], dtype="datetime64[h]")
    dias = ((fechas[train] - fechas[np.flatnonzero(t >= corte)[0]]) / np.timedelta64(24, "h")).astype(np.float32)
    clima = np.stack([y[train[h[train] == i]].mean(0) for i in range(24)])
    reg = ajustar_regional(x, h, y, train, dias)
    sectores = ajustar_sectores(reg, grilla, glat, glon, h, y, train, dias)
    cnn = ajustar_cnn(grilla, x, gfs, h, y, train, dias, clima)
    estado = {f"{n}_{k}": v for n, parte in (("reg", reg), ("cnn", cnn)) for k, v in parte.items()}
    base = ModeloHibrido(grilla, estado, "numpy").predecir(x[val], t[val])
    estado.update({f"zona_{k}": v for k, v in sectores.items()})
    modelo = ModeloHibrido(grilla, estado, "numpy")
    candidato = modelo.predecir(x[val], t[val])
    control = CORTE_CONTROL if corte == CORTE else "2024052300"
    precedente = t[val] < control
    for nombre, m in (("ajuste", precedente), ("control", ~precedente), ("total", slice(None))):
        for perfil, p in (("v3", base), ("v4", candidato)):
            score, error = metricas(p[m], y[val][m], clima[h[val][m]])
            print(f"{corte} | {nombre} | {perfil} | skill {score:.6f} | RMSE {error}", flush=True)

    if destino is not None:
        destino.mkdir(parents=True, exist_ok=True)
        pesos = destino / "cordillera_v4.npz"
        np.savez_compressed(pesos, **estado)
        with np.load(datos / "test.npz", allow_pickle=False) as archivo:
            tiempos = archivo["times"]
            pred = modelo.predecir(ventanas(archivo["X"], tiempos), tiempos)
        csv = destino / "submission_v4.csv"
        exportar_csv(datos, csv, pred, tiempos, grilla.forma)
        for ruta in (pesos, csv):
            print(f"{ruta.name} | {ruta.stat().st_size:,} bytes | SHA-256 {hashlib.sha256(ruta.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=ROOT / "data")
    parser.add_argument("--destino", type=Path, default=ROOT / "salidas" / "candidato_v4")
    parser.add_argument("--mayo", action="store_true", help="evalúa mayo sin generar un CSV de Kaggle")
    a = parser.parse_args()
    if a.mayo:
        ajustar(a.datos, "2024051600", "2024053100")
    else:
        ajustar(a.datos, CORTE, "2024070100", a.destino)
