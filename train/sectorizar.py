"""Ajusta cuatro expertos regionales y una CNN usando los datos oficiales."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from app.modelo import Grilla, ROOT, horas_utc, ventanas
from app.modelo_hibrido import ModeloHibrido, afinidad, distancia_normalizada, distancia_sector
from train.cnn_regional import ajustar_cnn
from train.entrenar import CORTE, exportar_csv
from train.mejorar import CORTE_CONTROL, metricas
from train.repuntar import ajustar_regional

FIN_OFICIAL = "2024070100"
CENTROS = ((-8.3, -78.3), (-8.3, -77.3), (-10.1, -78.3), (-10.1, -77.3))


PESOS_CANALES = np.array(((1., 1., .3, .3, 1., .3), (.3, .3, 1., 1., .3, 1.)), dtype=np.float32)


def ajustar_sectores(reg, grilla, lat_gfs, lon_gfs, h, y, train, dias, *, especializar=False):
    lat, lon = np.meshgrid(grilla.lats, grilla.lons, indexing="ij")
    lat_g, lon_g = np.meshgrid(lat_gfs[2:14], lon_gfs[2:11], indexing="ij")
    z = reg["referencias"]
    sinoptica = distancia_normalizada(z, z, reg["normas"], reg["escala_dist"])
    objetivo = ((y[train] - reg["clima"][h[train]]) / reg["esc_error"]).reshape(len(train), -1)
    objetivo = objetivo @ reg["base"].T
    prior = .015 / np.exp(dias / 34).clip(.12)
    pca = reg["pca"]
    proyecciones, escalas, coefs, mezcla = [], [], [], []
    def ajustar_experto(peso):
        mascara = np.broadcast_to(peso, reg["media"].shape).reshape(-1)
        autovalores, ejes = np.linalg.eigh(pca.T @ (pca * mascara[:, None] ** 2))
        proy = ejes[:, -160:] * np.sqrt(autovalores[-160:].clip(0))
        locales = z @ proy
        normas = np.sum(locales ** 2, axis=1)
        dist = distancia_normalizada(locales, locales, normas, 1)
        escala = np.median(dist)
        d = distancia_sector(sinoptica, dist / escala, especializar)
        horas = reg["horas_ref"]
        k = afinidad(d, horas[:, None], horas)
        k.flat[::len(k) + 1] += prior
        return proy, escala, np.linalg.solve(k, objetivo)

    for a, b in CENTROS:
        peso = np.exp(-.5 * ((lat_g - a) ** 2 + (lon_g - b) ** 2) / .6 ** 2).astype(np.float32)
        campo = peso[None, :, :, None]
        if especializar:
            grupos = zip(*(ajustar_experto(campo * p) for p in PESOS_CANALES))
            proy, escala, coef = (np.stack(grupo) for grupo in grupos)
        else:
            proy, escala, coef = ajustar_experto(campo)
        proyecciones.append(proy)
        escalas.append(escala)
        coefs.append(coef)
        mezcla.append(np.exp(-((lat - a) ** 2 + .8 * (lon - b) ** 2).ravel() / .6 ** 2))
    pesos = np.stack(mezcla).astype(np.float32)
    pesos /= pesos.sum(axis=0)
    return dict(proyecciones=np.stack(proyecciones), escalas=np.array(escalas),
                coeficientes=np.stack(coefs), mezcla=pesos)


def ajustar(datos, corte, fin, destino=None, *, final_oficial=False, especializar=False):
    if final_oficial and (corte != FIN_OFICIAL or destino is None):
        raise ValueError("El ajuste final usa todo train.npz oficial y requiere un directorio de salida.")
    with np.load(datos / "static.npz", allow_pickle=False) as archivo:
        grilla = Grilla(archivo)
        glat, glon = archivo["gfs_lats"], archivo["gfs_lons"]
    with np.load(datos / "train.npz", allow_pickle=False) as archivo:
        t, gfs = archivo["times"], archivo["X"]
        y = archivo["Y"].reshape(len(t), grilla.dem.size, 4)
    h, x = horas_utc(t), ventanas(gfs, t)
    train = np.flatnonzero(t < corte)
    val = (t >= corte) & (t < fin)
    if final_oficial and len(train) != len(t):
        raise ValueError("El archivo de entrenamiento rebasa el cierre del periodo oficial.")
    fechas = np.array([f"{s[:4]}-{s[4:6]}-{s[6:8]}T{s[8:10]}" for s in t], dtype="datetime64[h]")
    inicio = np.datetime64(f"{corte[:4]}-{corte[4:6]}-{corte[6:8]}T{corte[8:10]}", "h")
    dias = ((fechas[train] - inicio) / np.timedelta64(24, "h")).astype(np.float32)
    clima = np.stack([y[train[h[train] == i]].mean(0) for i in range(24)])
    reg = ajustar_regional(x, h, y, train, dias)
    sectores = ajustar_sectores(reg, grilla, glat, glon, h, y, train, dias, especializar=especializar)
    cnn = ajustar_cnn(grilla, x, gfs, h, y, train, dias, clima)
    estado = {f"{n}_{k}": v for n, parte in (("reg", reg), ("cnn", cnn)) for k, v in parte.items()}
    version = "v6" if especializar else "v5" if final_oficial else "v4"
    if final_oficial:
        print(f"Ajuste final con {len(train)} horas oficiales, hasta {t[train[-1]]} UTC.", flush=True)
        print("La validación comparable queda registrada en el notebook de v4.", flush=True)
    else:
        base = ModeloHibrido(grilla, estado, "numpy").predecir(x[val], t[val])
        comparados = [("v3", base)]
        if especializar:
            previo = ajustar_sectores(reg, grilla, glat, glon, h, y, train, dias)
            estado_v4 = estado | {f"zona_{k}": v for k, v in previo.items()}
            comparados.append(("v4", ModeloHibrido(grilla, estado_v4, "numpy").predecir(x[val], t[val])))
    estado.update({f"zona_{k}": v for k, v in sectores.items()})
    modelo = ModeloHibrido(grilla, estado, "numpy")
    if not final_oficial:
        candidato = modelo.predecir(x[val], t[val])
        control = CORTE_CONTROL if corte == CORTE else f"{corte[:6]}2300"
        precedente = t[val] < control
        comparados.append((version, candidato))
        for nombre, m in (("ajuste", precedente), ("control", ~precedente), ("total", slice(None))):
            for perfil, p in comparados:
                score, error = metricas(p[m], y[val][m], clima[h[val][m]])
                print(f"{corte} | {nombre} | {perfil} | skill {score:.6f} | RMSE {error}", flush=True)
        evaluadas = h[val] % 3 == 0
        for perfil, p in comparados:
            score, _ = metricas(p[evaluadas], y[val][evaluadas], clima[h[val][evaluadas]])
            print(f"{corte} | horas 00/03/06/09/12/15/18/21 UTC | {perfil} | skill {score:.6f}", flush=True)

    if destino is not None:
        destino.mkdir(parents=True, exist_ok=True)
        pesos = destino / f"cordillera_{version}.npz"
        np.savez_compressed(pesos, **estado)
        with np.load(datos / "test.npz", allow_pickle=False) as archivo:
            tiempos = archivo["times"]
            if final_oficial and min(tiempos) <= max(t):
                raise ValueError("Los periodos de entrenamiento y prueba se solapan.")
            pred = modelo.predecir(ventanas(archivo["X"], tiempos), tiempos)
        csv = destino / f"submission_{version}.csv"
        exportar_csv(datos, csv, pred, tiempos, grilla.forma)
        for ruta in (pesos, csv):
            print(f"{ruta.name} | {ruta.stat().st_size:,} bytes | SHA-256 {hashlib.sha256(ruta.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=ROOT / "data")
    parser.add_argument("--destino", type=Path)
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument("--mayo", action="store_true", help="evalúa mayo sin generar un CSV de Kaggle")
    modo.add_argument("--final-oficial", action="store_true", help="entrena con todo train.npz y genera v5")
    parser.add_argument("--canales", action="store_true", help="usa expertos termodinámicos y de viento")
    a = parser.parse_args()
    if a.mayo:
        ajustar(a.datos, "2024051600", "2024053100", especializar=a.canales)
    elif a.final_oficial:
        carpeta = "candidato_v6" if a.canales else "candidato_v5"
        destino = a.destino or ROOT / "salidas" / carpeta
        ajustar(a.datos, FIN_OFICIAL, FIN_OFICIAL, destino, final_oficial=True, especializar=a.canales)
    else:
        destino = a.destino or (None if a.canales else ROOT / "salidas" / "candidato_v4")
        ajustar(a.datos, CORTE, FIN_OFICIAL, destino, especializar=a.canales)
