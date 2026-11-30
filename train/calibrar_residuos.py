"""Entrena Cordillera v7 usando errores generados en ventanas temporales excluidas."""
import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np

from app.calibracion import ESCALA, Corrector, describir_relieve, rasgos, transformar
from app.modelo import Grilla, ROOT, horas_utc, ventanas
from app.modelo_hibrido import PESO_CNN, ModeloHibrido, ModeloRegional
from train.cnn_regional import ajustar_cnn
from train.entrenar import exportar_csv
from train.mejorar import metricas
from train.repuntar import ajustar_regional
from train.sectorizar import FIN_OFICIAL, ajustar, ajustar_sectores

CORTES = ("2024031500", "2024040100", "2024041600", "2024050100", "2024051600",
          "2024060100", "2024061600", FIN_OFICIAL)
DIAS_CALIBRACION = 42
CORTES_VALIDACION = ("2024041600", "2024051600", "2024061600")


def fecha(s):
    return np.datetime64(f"{s[:4]}-{s[4:6]}-{s[6:8]}T{s[8:10]}", "h")


def cargar(datos):
    with np.load(datos / "static.npz", allow_pickle=False) as f:
        grilla, lat, lon = Grilla(f), f["gfs_lats"], f["gfs_lons"]
    with np.load(datos / "train.npz", allow_pickle=False) as f:
        t, gfs, y = f["times"], f["X"], f["Y"]
    return grilla, lat, lon, t, gfs, ventanas(gfs, t), horas_utc(t), y.reshape(len(t), grilla.dem.size, 4)


def estado_regional(grilla, lat, lon, x, h, y, ent, dias):
    reg = ajustar_regional(x, h, y, ent, dias)
    zona = ajustar_sectores(reg, grilla, lat, lon, h, y, ent, dias, especializar=True)
    return {f"{n}_{k}": a for n, parte in (("reg", reg), ("zona", zona)) for k, a in parte.items()}


def pronosticos_causales(grilla, lat, lon, t, x, h, y, corte):
    """Ajusta los predictores con datos anteriores a cada bloque de calibración."""
    calendario = np.array([fecha(s) for s in t])
    pred = np.full_like(y, np.nan)
    indices = np.flatnonzero(
        (t >= CORTES[0]) & (t < corte) & (calendario >= fecha(corte) - np.timedelta64(DIAS_CALIBRACION, "D"))
    )
    if not len(indices):
        raise ValueError("El corte no tiene pronósticos causales previos para calibración.")
    for inicio, fin in zip(CORTES, CORTES[1:]):
        val = indices[(t[indices] >= inicio) & (t[indices] < fin)]
        if not len(val):
            continue
        ent = np.flatnonzero(t < inicio)
        dias = ((calendario[ent] - fecha(inicio)) / np.timedelta64(24, "h")).astype(np.float32)
        regional = ModeloRegional(grilla, estado_regional(grilla, lat, lon, x, h, y, ent, dias))
        for bloque in np.array_split(val, (len(val) + 31) // 32):
            pred[bloque] = regional.predecir_regional(x[bloque], h[bloque])
        assert max(t[ent]) < min(t[val]) and max(t[val]) < corte
        print(f"Corte {inicio} | {len(ent)} horas de ajuste | {len(val)} horas de calibración", flush=True)
    assert np.isfinite(pred[indices]).all()
    return pred, indices


def ajustar_corrector(grilla, x, h, y, regional, indices):
    terreno = describir_relieve(grilla)
    rng = np.random.default_rng(188)
    entradas, objetivos = [], []
    for bloque in np.array_split(indices, (len(indices) + 15) // 16):
        puntos = rng.choice(grilla.dem.size, 192, replace=False)
        pronostico = regional[bloque]
        f = rasgos(grilla, terreno, x[bloque], h[bloque], pronostico, puntos)
        e = (y[bloque][:, puntos] - pronostico[:, puntos]) / ESCALA
        entradas.append(f.reshape(-1, f.shape[-1]))
        objetivos.append(e.reshape(-1, 4))
    x0, y0 = np.concatenate(entradas), np.concatenate(objetivos)
    media, desv = x0.mean(0), x0.std(0).clip(1.e-4)
    proyeccion = np.random.default_rng(411).standard_normal((x0.shape[1], 128), dtype=np.float32)
    proyeccion *= np.float32(.18 / np.sqrt(x0.shape[1]))
    phi = transformar(x0, media, desv, proyeccion)
    matriz = phi.T @ phi
    matriz.flat[::len(matriz) + 1] += .008 * len(phi)
    coefs = np.linalg.solve(matriz, phi.T @ y0)
    print(f"Corrección ajustada en {len(indices)} horas causales y {len(phi)} muestras de celdas.", flush=True)
    return dict(corr_media=media, corr_desv=desv, corr_proyeccion=proyeccion, corr_coeficientes=coefs)


def validar(datos, corte):
    grilla, lat, lon, t, gfs, x, h, y = cargar(datos)
    pred_causal, indices = pronosticos_causales(grilla, lat, lon, t, x, h, y, corte)
    correccion = ajustar_corrector(grilla, x, h, y, pred_causal, indices)
    corrector = Corrector(grilla, correccion)
    ent = np.flatnonzero(t < corte)
    dias = ((np.array([fecha(s) for s in t[ent]]) - fecha(corte)) / np.timedelta64(24, "h")).astype(np.float32)
    clima = np.stack([y[ent[h[ent] == i]].mean(0) for i in range(24)])
    estado = estado_regional(grilla, lat, lon, x, h, y, ent, dias)
    estado.update({f"cnn_{k}": v for k, v in ajustar_cnn(grilla, x, gfs, h, y, ent, dias, clima).items()})
    modelo = ModeloHibrido(grilla, estado, "numpy")
    fin = CORTES[CORTES.index(corte) + 1]
    val = np.flatnonzero((t >= corte) & (t < fin) & (h % 3 == 0))
    bases, ajustados = [], []
    for lote in np.array_split(val, (len(val) + 23) // 24):
        regional = modelo.predecir_regional(x[lote], h[lote])
        espacial = modelo.predecir_espacial(x[lote], h[lote])
        base = regional + PESO_CNN * (espacial - regional)
        bases.append(base)
        ajustados.append(corrector.aplicar(x[lote], h[lote], regional, base))
    base, candidato = np.concatenate(bases), np.concatenate(ajustados)
    control = t[val] >= f"{corte[:6]}2300"
    for tramo, muestra in (("horas Kaggle", slice(None)), ("desde el día 23", control)):
        for version, pred in (("v6", base), ("v7", candidato)):
            score, rmse = metricas(pred[muestra], y[val][muestra], clima[h[val][muestra]])
            print(f"{corte} | {tramo} | {version} | skill {score:.6f} | RMSE {rmse}")

    rh = y[val, :, 0]
    for tramo, celdas in (("RH < 30 %", rh < 30), ("RH ≥ 90 %", rh >= 90), ("todo RH", np.ones_like(rh, dtype=bool))):
        for version, pred in (("v6", base), ("v7", candidato)):
            error = (pred[..., 0] - rh)[celdas]
            rmse = np.sqrt(np.mean(error ** 2))
            print(f"{tramo} | {len(error)} celdas-hora | {version} | RMSE {rmse:.3f} pp | sesgo {error.mean():+.3f} pp")


def entrenar(datos, destino, base=None):
    grilla, lat, lon, t, _, x, h, y = cargar(datos)
    pred_causal, indices = pronosticos_causales(grilla, lat, lon, t, x, h, y, FIN_OFICIAL)
    correccion = ajustar_corrector(grilla, x, h, y, pred_causal, indices)
    with tempfile.TemporaryDirectory() as temp:
        if base is None:
            base_dir = Path(temp)
            ajustar(datos, FIN_OFICIAL, FIN_OFICIAL, base_dir, final_oficial=True, especializar=True)
            base = base_dir / "cordillera_v6.npz"
        with np.load(base, allow_pickle=False) as archivo:
            estado = dict(archivo)
    if estado["zona_proyecciones"].ndim != 4 or len(estado["reg_referencias"]) != len(t):
        raise ValueError("La base debe ser Cordillera v6 ajustada con todo train.npz.")
    estado.update(correccion)

    with np.load(datos / "test.npz", allow_pickle=False) as archivo:
        tiempos = archivo["times"]
        if min(tiempos) <= max(t):
            raise ValueError("Se solapan entrenamiento y prueba.")
        prediccion = ModeloHibrido(grilla, estado, "numpy").predecir(ventanas(archivo["X"], tiempos), tiempos)
    destino.mkdir(parents=True, exist_ok=True)
    pesos, csv = destino / "cordillera_v7.npz", destino / "submission_v7.csv"
    np.savez_compressed(pesos, **estado)
    exportar_csv(datos, csv, prediccion, tiempos, grilla.forma)
    for ruta in (pesos, csv):
        print(f"{ruta.name} | {ruta.stat().st_size:,} bytes | SHA-256 {hashlib.sha256(ruta.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datos", type=Path, default=ROOT / "data")
    p.add_argument("--destino", type=Path, default=ROOT / "salidas" / "candidato_v7")
    modo = p.add_mutually_exclusive_group()
    modo.add_argument("--base", type=Path, help="checkpoint v6 existente para omitir su reentrenamiento")
    modo.add_argument("--validar", choices=CORTES_VALIDACION, metavar="CORTE_UTC",
                      help="compara v6 y v7 en un corte: " + ", ".join(CORTES_VALIDACION))
    a = p.parse_args()
    if a.validar:
        validar(a.datos, a.validar)
    else:
        entrenar(a.datos, a.destino, a.base)
