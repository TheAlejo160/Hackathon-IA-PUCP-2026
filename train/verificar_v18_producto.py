"""Compara el CSV congelado de V18 con la inferencia NumPy del visor."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from app.modelo import ROOT, ventanas
from app.modelo_v17 import ESTADOS_V18, VERIFICACION_V18, ModeloV17, sha256
from train.entrenar import VARIABLES, exportar_csv

FILAS = 646_800
HORAS = 792
TOLERANCIA_MILESIMAS = 10


def main():
    datos = ROOT / "data"
    test = datos / "test.npz"
    referencia = VERIFICACION_V18.with_name("submission_v18.csv")
    salida = VERIFICACION_V18.with_name("paridad_producto_v18.json")
    manifiesto = json.loads(VERIFICACION_V18.read_text(encoding="utf-8"))
    hash_referencia = sha256(referencia)
    if hash_referencia != manifiesto["csv_sha256"]:
        raise ValueError("El CSV de referencia no coincide con el SHA-256 congelado de V18.")

    modelo = ModeloV17(estados_v18=ESTADOS_V18)
    insumos = {ruta: modelo.hashes[nombre] for nombre, ruta in modelo.archivos.items()}
    insumos.update({ruta: sha256(ruta) for ruta in (test, datos / "sample_submission.csv")})
    for ruta, digest in insumos.items():
        if digest != manifiesto["sha256"][ruta.relative_to(ROOT).as_posix()]:
            raise ValueError(f"El SHA-256 de {ruta} no coincide con V18.")

    with np.load(test, allow_pickle=False) as archivo:
        tiempos = archivo["times"]
        x = ventanas(archivo["X"], tiempos)
    if len(tiempos) != HORAS:
        raise ValueError(f"Se esperaban {HORAS} horas de test.")

    print(f"Infiriendo {HORAS} horas de V18 con NumPy.", flush=True)
    inicio = perf_counter()
    mapas = modelo.predecir(x, tiempos)
    segundos = perf_counter() - inicio
    with TemporaryDirectory(prefix="cordillera-v18-") as carpeta:
        temporal = Path(carpeta) / referencia.name
        exportar_csv(datos, temporal, mapas.reshape(HORAS, -1, len(VARIABLES)), tiempos, modelo.grilla.forma)
        generado = pd.read_csv(temporal)
        hash_generado = sha256(temporal)

    esperado = pd.read_csv(referencia)
    for csv in (esperado, generado):
        if len(csv) != FILAS or list(csv.columns) != ["id", *VARIABLES]:
            raise ValueError("El CSV no tiene las 646 800 filas y columnas oficiales.")
    ids_exactos = generado["id"].equals(esperado["id"])
    actual, congelado = (csv[VARIABLES].to_numpy(dtype=np.float64) for csv in (generado, esperado))
    if not (np.isfinite(actual).all() and np.isfinite(congelado).all()):
        raise ValueError("El CSV contiene valores no finitos.")
    # La comparación en milésimas evita errores binarios en el umbral de 0,01.
    delta = np.abs(np.rint(actual * 1000) - np.rint(congelado * 1000))
    maximos = delta.max(axis=0)
    aprobado = bool(ids_exactos and maximos.max() <= TOLERANCIA_MILESIMAS)
    informe = {
        "version": modelo.version,
        "id_modelo": modelo.id_modelo,
        "horas_test": len(tiempos),
        "filas": len(generado),
        "ids_exactos": ids_exactos,
        "diferencia_maxima": dict(zip(VARIABLES, (maximos / 1000).tolist())),
        "valores_distintos": dict(zip(VARIABLES, np.count_nonzero(delta, axis=0).tolist())),
        "tolerancia": TOLERANCIA_MILESIMAS / 1000,
        "csv_referencia_sha256": hash_referencia,
        "csv_generado_sha256": hash_generado,
        "tiempo_inferencia_s": round(segundos, 2),
        "aprobado": aprobado,
    }
    contenido = json.dumps(informe, ensure_ascii=False, indent=2) + "\n"
    salida.write_text(contenido, encoding="utf-8")
    print(contenido, end="")
    return 0 if aprobado else 1


if __name__ == "__main__":
    raise SystemExit(main())
