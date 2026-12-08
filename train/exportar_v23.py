"""Ajusta las seis semillas nuevas de V23 en MPS y exporta con el NumPy del visor."""

import argparse
import fcntl
import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from app.calibracion import describir_relieve
from app.modelo import ROOT, ventanas
from app.modelo_v17 import (
    CORRECCION_V17, DESTINO_V23, ESTADOS_V18, PESOS_V10, PESOS_V11, PESOS_V14,
    SEMILLAS_V23, VERIFICACION_V18, ModeloV17, rutas_estados_v23, sha256,
)
from train import entrenar_v13 as v13
from train import entrenar_v14 as v14
from train import experimento_v18_bagging as v18
from train.calibrar_residuos import cargar
from train.entrenar import exportar_csv
from train.experimento_v14 import UNetGeoMultiescala
from train.experimento_u4_geografica import U4Geografica, mapa_sinoptico
from train.experimento_v22_u5_ancha import ANCHO
from train.sectorizar import FIN_OFICIAL

RESULTADOS = ROOT / "salidas" / "experimentos_v23_mps" / "resultados_v23.json"
FUENTES = tuple(ROOT / p for p in (
    "app/modelo.py", "app/calibracion.py", "app/modelo_v17.py", "app/modelo_hibrido.py",
    "train/exportar_v23.py", "train/entrenar.py", "train/entrenar_v13.py", "train/entrenar_v14.py",
    "train/calibrar_residuos.py", "train/cnn_regional.py", "train/experimento_v12.py", "train/experimento_v13.py",
    "train/experimento_v14.py", "train/experimento_v18_bagging.py",
    "train/experimento_u4_geografica.py", "train/experimento_v22_u5_ancha.py", "train/experimento_v23.py",
))


def exigir_aprobacion(ruta):
    try:
        informe = v18._leer_json(ruta)
    except FileNotFoundError as error:
        raise ValueError(f"Falta el resultado causal de V23: {ruta}") from error
    if informe.get("resumen", {}).get("aprobado") is not True:
        raise ValueError(f"V23 requiere resumen.aprobado = true en {ruta}.")


def _estado_final(ruta, entrada, dispositivo, estado_v14, mapa, huellas):
    rama, semilla = ruta.stem.split("-")
    semilla = int(semilla)
    firma = json.dumps([huellas, str(torch.__version__), str(dispositivo), rama, semilla, ANCHO], sort_keys=True)
    if ruta.is_file():
        with np.load(ruta, allow_pickle=False) as archivo:
            if str(archivo.get("firma")) == firma:
                return ruta

    print(f"Entrenando {ruta.stem} en {dispositivo}", flush=True)
    clima = estado_v14["ancla_clima"] + estado_v14["v13_clima_des_delta"].astype(np.float32)
    if rama == "u4geo":
        # El entrenador oficial resuelve UNetV13SatViento desde su propio módulo.
        with patch.object(v13, "UNetV13SatViento", partial(U4Geografica, mapa=mapa)):
            _, estado, segundos = v13.entrenar_u4_oficial(*entrada, dispositivo, semilla=semilla)
        clima_des, clima_gfs = estado["v13_u4_clima_des"], estado["v13_u4_clima_gfs"]
        estado = v13.compactar_v13_float16(estado)
        estado.update(u4_geo=np.int8(1), u4_geo_indices=mapa[0], u4_geo_pesos=mapa[1])
    else:
        with patch.object(v14, "UNetGeoMultiescala", lambda *a, **k: UNetGeoMultiescala(
            *a, **{**k, "base": ANCHO["base_ch"], "base_sin": ANCHO["base_sin"]},
        )):
            _, estado, aux, segundos = v14.entrenar_u5_oficial(*entrada, dispositivo, semilla=semilla)
        clima_des, clima_gfs = aux["clima_des"], aux["clima_gfs"]

    if not (np.allclose(clima_des, clima, atol=2e-2)
            and np.allclose(clima_gfs, estado_v14["ancla_clima_gfs"], atol=2e-2)):
        raise ValueError(f"La climatología de {rama} no coincide con las anclas de V18.")
    v18._guardar_npz(ruta, **estado, firma=firma, segundos=segundos)
    torch.mps.empty_cache()
    return ruta


def cargar_test(datos):
    with np.load(datos / "test.npz", allow_pickle=False) as archivo:
        tiempos = archivo["times"]
        x = archivo["X"]
    if x.shape != (792, 17, 13, 4) or tiempos.shape != (792,) or np.any(tiempos[1:] <= tiempos[:-1]):
        raise ValueError("Forma u orden de las horas oficiales de test inválidos.")
    return ventanas(x, tiempos), tiempos


def _predecir_csv(modelo, datos, salida, x, tiempos):
    pred = modelo.predecir(x, tiempos).reshape(len(tiempos), -1, 4)
    if not np.isfinite(pred).all():
        raise ValueError(f"El modelo {modelo.version} produjo mapas no finitos.")
    exportar_csv(datos, salida, pred, tiempos, modelo.grilla.forma)
    return v13.verificar_csv(datos, salida)


def verificar_control_v18(datos, x, tiempos):
    referencia = VERIFICACION_V18.with_name("submission_v18.csv")
    congelado = v18._leer_json(VERIFICACION_V18)
    hash_csv = sha256(referencia)
    if hash_csv != congelado["csv_sha256"]:
        raise ValueError("El SHA-256 de submission_v18.csv difiere del registrado.")
    modelo = ModeloV17(estados_v18=ESTADOS_V18)
    huellas = v18._huellas((*modelo.archivos.values(), datos / "test.npz", datos / "sample_submission.csv"))
    if any(congelado["sha256"].get(ruta) != digest for ruta, digest in huellas.items()):
        raise ValueError("Los insumos del control no coinciden con los de V18.")
    print("Reproduciendo el CSV V18 con NumPy.", flush=True)
    with TemporaryDirectory(prefix="cordillera-control-v18-") as carpeta:
        salida = Path(carpeta) / referencia.name
        _predecir_csv(modelo, datos, salida, x, tiempos)
        if sha256(salida) != hash_csv:
            raise ValueError("El control NumPy difiere de submission_v18.csv.")
    return hash_csv


def exportar(destino):
    exigir_aprobacion(RESULTADOS)
    dispositivo = v18._mps()
    torch.set_num_threads(4)
    datos = ROOT / "data"
    destino = Path(destino).resolve()
    destino.mkdir(parents=True, exist_ok=True)
    with (destino / ".exportacion_v23.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _exportar(datos, destino, dispositivo)


def _exportar(datos, destino, dispositivo):
    csv = destino / "submission_v23.csv"
    verificacion = destino / "verificacion_v23.json"
    if csv.exists() or verificacion.exists():
        raise FileExistsError(f"Ya existe una exportación V23 en {destino}.")
    carga = (datos / n for n in ("train.npz", "static.npz", "test.npz", "sample_submission.csv"))
    insumos = v18._huellas((*carga, PESOS_V10, PESOS_V11, PESOS_V14, CORRECCION_V17,
                           RESULTADOS, VERIFICACION_V18, *ESTADOS_V18, *FUENTES))
    x, tiempos = cargar_test(datos)
    hash_control = verificar_control_v18(datos, x, tiempos)

    g, _, _, t_ent, _, x_ent, h_ent, y_ent = cargar(datos)
    if len(t_ent) != 2935 or max(t_ent) >= min(FIN_OFICIAL, tiempos[0]):
        raise ValueError("Se requieren las 2 935 horas oficiales de ajuste, previas a test.")
    with np.load(datos / "static.npz", allow_pickle=False) as archivo:
        mapa = mapa_sinoptico(*(archivo[k] for k in ("gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons")))
    with np.load(PESOS_V14, allow_pickle=False) as archivo:
        estado_v14 = {k: archivo[k] for k in ("ancla_clima", "ancla_clima_gfs", "v13_clima_des_delta")}

    entrada = g, describir_relieve(g), x_ent, h_ent, y_ent, t_ent
    (destino / "estados").mkdir(exist_ok=True)
    rutas = rutas_estados_v23(destino)
    for ruta in rutas:
        _estado_final(ruta, entrada, dispositivo, estado_v14, mapa, insumos)
    del entrada, x_ent, y_ent

    modelo = ModeloV17(destino_v23=destino)
    with TemporaryDirectory(prefix=".v23-", dir=destino) as carpeta:
        temporal = Path(carpeta)
        salida = temporal / csv.name
        control = _predecir_csv(modelo, datos, salida, x, tiempos)
        hash_csv = sha256(salida)
        huellas = insumos | v18._huellas(rutas)
        huellas[str(VERIFICACION_V18.with_name("submission_v18.csv").relative_to(ROOT))] = hash_control
        huellas[str(csv.relative_to(ROOT) if csv.is_relative_to(ROOT) else csv)] = hash_csv
        v18._guardar_json(temporal / verificacion.name, {
            "version": modelo.version, "id_modelo": modelo.id_modelo, "dispositivo": str(dispositivo),
            "torch": str(torch.__version__), "numpy": np.__version__,
            "horas_entrenamiento": len(t_ent), "horas_test": len(tiempos),
            "semillas": {"u2": v18.semillas_rama("u2"), "u3": v18.semillas_rama("u3"), **SEMILLAS_V23},
            "ancho_u5": ANCHO, "sha256": huellas, "csv_sha256": hash_csv, "verificacion_csv": control,
            "control_v18": {"identico": True, "csv_sha256": hash_control},
        })
        salida.replace(csv)
        (temporal / verificacion.name).replace(verificacion)
    print(f"{csv} | SHA-256 {hash_csv}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destino", type=Path, default=DESTINO_V23,
                        help="Carpeta para estados, CSV y verificación V23.")
    args = parser.parse_args()
    try:
        exportar(args.destino)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
