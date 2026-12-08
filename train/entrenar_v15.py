"""Aplica a test.npz la corrección causal V15, solo si aprobó el backtest temporal."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from app.modelo import ROOT, Grilla, horas_utc, ventanas
from app.modelo_hibrido import ModeloHibrido
from train.entrenar import VARIABLES, exportar_csv
from train.entrenar_v13 import (
    predecir_u2_numpy,
    predecir_u3_numpy,
    predecir_u4_numpy,
    verificar_csv,
)
from train.entrenar_v14 import (
    PESO_V14_M1,
    PESO_V14_U2,
    PESO_V14_U3,
    PESO_V14_U4,
    PESO_V14_U5,
    predecir_m1_numpy,
    predecir_u5_numpy,
)
from train.estructuras_aprendizaje import ArbolBinarioExpertos
from train.experimento_v15 import aplicar_expertos, aprobado, caracteristicas_v15, validar_pesos_v14


def sha256(ruta):
    digest = hashlib.sha256()
    with ruta.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def verificar_paridad_csv_v14(datos, ruta_csv, prediccion, tiempos, forma):
    ids = pd.read_csv(datos / "sample_submission.csv", usecols=["id"])
    partes = ids["id"].str.split("_", expand=True)
    indices = partes[0].map({tiempo: i for i, tiempo in enumerate(tiempos)}).to_numpy()
    pixeles = partes[1].astype(int) * forma[1] + partes[2].astype(int)
    esperado = prediccion[indices, pixeles].round(3)
    anterior = pd.read_csv(ruta_csv, usecols=["id", *VARIABLES])
    if not np.array_equal(anterior["id"].to_numpy(), ids["id"].to_numpy()):
        raise ValueError("El CSV V14 no conserva el orden oficial de IDs.")
    if not np.array_equal(anterior[VARIABLES].to_numpy(dtype=esperado.dtype), esperado):
        raise ValueError("La inferencia NumPy del checkpoint V14 no coincide con su CSV verificado.")


def inferir_v14(datos, base_v11, base_v14):
    """Reconstruye el ensamble V14 y sus diferencias por experto."""
    with np.load(datos / "static.npz", allow_pickle=False) as f:
        grilla = Grilla(f)
    with np.load(datos / "train.npz", allow_pickle=False) as f:
        ultimo_entrenamiento = max(f["times"])
    with np.load(datos / "test.npz", allow_pickle=False) as f:
        tiempos = f["times"]
        if min(tiempos) <= ultimo_entrenamiento:
            raise ValueError("Se solapan train.npz y test.npz.")
        x = ventanas(f["X"], tiempos)
    h = horas_utc(tiempos)

    with np.load(base_v14, allow_pickle=False) as f:
        estado_v14 = dict(f)
    validar_pesos_v14(estado_v14)
    with np.load(base_v11, allow_pickle=False) as f:
        estado_v11 = dict(f)
    base = ModeloHibrido(grilla, estado_v11, "numpy").predecir(x, tiempos)
    u2 = predecir_u2_numpy(grilla, estado_v14, x, h)
    u3 = predecir_u3_numpy(grilla, estado_v14, x, h)
    u4 = predecir_u4_numpy(grilla, estado_v14, x, h)
    u5 = predecir_u5_numpy(grilla, estado_v14, x, h)
    m1 = predecir_m1_numpy(grilla, estado_v14, x, h)
    pred_v14 = (
        base
        + PESO_V14_U2 * (u2 - base)
        + PESO_V14_U3 * (u3 - base)
        + PESO_V14_U4 * (u4 - base)
        + PESO_V14_U5 * (u5 - base)
        + PESO_V14_M1 * (m1 - base)
    )
    pred_v14[..., 0] = np.clip(pred_v14[..., 0], 0.0, 100.0)
    deltas = np.stack((u2, u3, u4, u5, m1), axis=-1) - pred_v14[..., None]
    return grilla, x, h, tiempos, pred_v14, deltas


def ejecutar(datos, base_v11, base_v14, estado_v15, destino):
    if not estado_v15.is_file():
        raise FileNotFoundError(f"V15 no aprobó el backtest o falta su estado: {estado_v15}")
    ruta_resultados = estado_v15.with_name("resultados_v15.json")
    resultados = json.loads(ruta_resultados.read_text(encoding="utf-8"))
    if resultados["resumen"]["aceptado"] is not True or not aprobado(resultados["detalle"]):
        raise ValueError("El informe V15 no acredita los 12 tramos requeridos para exportar.")
    if not base_v14.is_file():
        raise FileNotFoundError(f"No existe el checkpoint V14: {base_v14}")
    csv_v14 = base_v14.parent / "submission_v14.csv"
    if not csv_v14.is_file():
        raise FileNotFoundError(f"Falta el CSV verificado del checkpoint V14: {csv_v14}")
    destino.mkdir(parents=True, exist_ok=True)
    ruta_csv = destino / "submission_v15.csv"
    ruta_modelo = destino / "correccion_v15.npz"
    ruta_verificacion = destino / "verificacion_v15.json"
    if any(ruta.exists() for ruta in (ruta_csv, ruta_modelo, ruta_verificacion)):
        raise FileExistsError(f"El destino ya contiene artefactos V15: {destino}")

    hash_base = sha256(base_v14)
    with np.load(estado_v15, allow_pickle=False) as f:
        hash_esperado = str(f["base_v14_sha256"].item())
        reglas = f["arboles"]
        version_rasgos = int(f["caracteristicas_version"])
    if hash_base != hash_esperado or hash_base != resultados["base_v14_sha256"]:
        raise ValueError("El checkpoint V14 no coincide con el usado para validar la corrección.")
    if version_rasgos != 1 or reglas.shape != (4, 6):
        raise ValueError("El estado V15 tiene una versión o forma de características desconocida.")
    arboles = [ArbolBinarioExpertos.deserializar(regla) for regla in reglas]

    grilla, x, h, tiempos, pred_v14, deltas = inferir_v14(datos, base_v11, base_v14)
    verificar_paridad_csv_v14(datos, csv_v14, pred_v14, tiempos, grilla.forma)
    rasgos = caracteristicas_v15(grilla, x, h, pred_v14)
    pred_v15 = aplicar_expertos(pred_v14, rasgos, deltas, arboles)

    with TemporaryDirectory(prefix=".v15-", dir=destino) as temporal:
        temporal = Path(temporal)
        csv_temporal = temporal / ruta_csv.name
        modelo_temporal = temporal / ruta_modelo.name
        verificacion_temporal = temporal / ruta_verificacion.name
        np.savez_compressed(
            modelo_temporal,
            arboles=reglas,
            base_v14_sha256=np.array(hash_base),
            caracteristicas_version=np.int32(version_rasgos),
        )
        exportar_csv(datos, csv_temporal, pred_v15, tiempos, grilla.forma)
        chequeo = verificar_csv(datos, csv_temporal)
        verificacion = {
            "base_v14_sha256": hash_base,
            "correccion_v15_sha256": sha256(modelo_temporal),
            "submission_v15_sha256": sha256(csv_temporal),
            "horas_test": int(len(tiempos)),
            "verificacion_csv": chequeo,
        }
        verificacion_temporal.write_text(json.dumps(verificacion, indent=2), encoding="utf-8")
        modelo_temporal.replace(ruta_modelo)
        csv_temporal.replace(ruta_csv)
        verificacion_temporal.replace(ruta_verificacion)
    print(f"V15 listo: {ruta_csv} | SHA-256 {verificacion['submission_v15_sha256']}", flush=True)
    print(f"CSV verificado: {chequeo['filas']} filas, IDs exactos={chequeo['ids_exactos']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=ROOT / "data")
    parser.add_argument("--base-v11", type=Path, default=ROOT / "models" / "cordillera_v11.npz")
    parser.add_argument("--base-v14", type=Path, default=ROOT / "salidas" / "candidato_v14_mps" / "cordillera_v14.npz")
    parser.add_argument("--estado-v15", type=Path, default=ROOT / "salidas" / "experimentos_v15_mps" / "estado_v15.npz")
    parser.add_argument("--destino", type=Path, default=ROOT / "salidas" / "candidato_v15_mps")
    args = parser.parse_args()
    ejecutar(args.datos, args.base_v11, args.base_v14, args.estado_v15, args.destino)
