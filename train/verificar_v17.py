"""Verifica la paridad entre app/modelo_v17.py y los CSV de V14/V17, sin PyTorch.

Uso, con los archivos de Rodrigo en salidas/candidato_v14_mps/ y salidas/candidato_v17_mps/:

    python -m train.verificar_v17 --manifiesto models/cordillera_v17.json \
        --csv-v17 salidas/candidato_v17_mps/submission_v17.csv \
        --csv-v14 salidas/candidato_v14_mps/submission_v14.csv \
        --salida-csv salidas/paridad_v17/submission_v17.csv

1. Comprueba el SHA-256 de cada checkpoint del manifiesto y de los CSV (--sha-csv-v17/v14).
2. Ejecuta la misma inferencia que el visor (app.modelo.Modelo) sobre test.npz.
3. Redondea a 3 decimales como train.entrenar.exportar_csv y compara fila por fila.

Resultado: "idéntico" si todos los valores coinciden; "equivalente" si solo difieren en una
unidad de redondeo (0,001), algo esperable cuando el CSV se generó con otra BLAS (p. ej.,
Accelerate en Mac frente a OpenBLAS en Windows); "falla" en cualquier otro caso (código 1).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.modelo import ROOT, Modelo, ventanas

VARIABLES = ["RH", "T", "U", "V"]
FILAS = 646800
SHA_CSV_V17 = "1129e2e994d448de12dca7fd0bf8d6fbe167a3bb0ddff98fa5e9bde7f73b8cba"
SHA_CSV_V14_MPS = "3a9be847828d00b4cf665a3d944ecae2c86904a4c4566cd3611b4ca428520d88"
TOLERANCIA = 0.0011  # una unidad del redondeo a 3 decimales, con margen de coma flotante


def sha256(ruta):
    digest = hashlib.sha256()
    with Path(ruta).open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def indices_csv(datos, tiempos, forma):
    ids = pd.read_csv(datos / "sample_submission.csv", usecols=["id"])
    partes = ids["id"].str.split("_", expand=True)
    indices = partes[0].map({t: i for i, t in enumerate(tiempos)}).to_numpy()
    if np.isnan(indices.astype(float)).any():
        raise ValueError("sample_submission.csv pide tiempos que no están en test.npz.")
    pixeles = (partes[1].astype(int) * forma[1] + partes[2].astype(int)).to_numpy()
    return ids, indices.astype(int), pixeles


def exportar_csv(ids, indices, pixeles, pred, salida):
    """Mismo formato que train.entrenar.exportar_csv (sin importar PyTorch)."""
    resultado = pred[indices, pixeles]
    assert np.isfinite(resultado).all() and ids["id"].is_unique and len(ids) == FILAS
    tabla = ids.copy()
    tabla[VARIABLES] = resultado.round(3)
    salida.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(salida, index=False)


def comparar(ruta_csv, ids, esperado):
    csv = pd.read_csv(ruta_csv)
    if list(csv.columns) != ["id", *VARIABLES] or len(csv) != FILAS:
        raise ValueError(f"{ruta_csv} no tiene el formato oficial.")
    if not np.array_equal(csv["id"].to_numpy(), ids["id"].to_numpy()):
        raise ValueError(f"{ruta_csv} no conserva el orden de IDs de sample_submission.csv.")
    # Igual que train.entrenar_v15.verificar_paridad_csv_v14: comparar en el dtype de la predicción.
    valores = csv[VARIABLES].to_numpy(dtype=esperado.dtype)
    distintos = (valores != esperado).sum(axis=0)
    diferencia = np.abs(valores.astype(np.float64) - esperado.astype(np.float64))
    maximo = diferencia.max(axis=0)
    estado = ("idéntico" if not distintos.any()
              else "equivalente" if maximo.max() <= TOLERANCIA else "falla")
    return {
        "estado": estado,
        "valores_distintos": dict(zip(VARIABLES, map(int, distintos))),
        "diferencia_maxima": dict(zip(VARIABLES, map(float, maximo.round(6)))),
        "diferencia_media": dict(zip(VARIABLES, map(float, diferencia.mean(axis=0).round(8)))),
    }


def verificar(args):
    informe = {"manifiesto": str(args.manifiesto), "sha256": {}}
    for nombre, ruta, esperado in (("csv_v17", args.csv_v17, args.sha_csv_v17),
                                   ("csv_v14", args.csv_v14, args.sha_csv_v14)):
        if ruta is None:
            continue
        real = sha256(ruta)
        informe["sha256"][nombre] = {"ruta": str(ruta), "real": real, "esperado": esperado,
                                     "coincide": esperado in (None, "", real)}

    inicio = time.perf_counter()
    modelo = Modelo(args.manifiesto)  # comprueba el SHA-256 de cada checkpoint del manifiesto
    v17 = modelo.alternativo
    informe["sha256"].update({parte: {"ruta": str(ruta), "real": v17.hashes[parte], "coincide": True}
                              for parte, ruta in v17.archivos.items()})
    informe["version"] = v17.version
    informe["tiempo_carga_s"] = round(time.perf_counter() - inicio, 2)

    with np.load(args.datos / "train.npz", allow_pickle=False) as f:
        ultimo_entrenamiento = max(f["times"])
    with np.load(args.datos / "test.npz", allow_pickle=False) as f:
        tiempos, x = f["times"], ventanas(f["X"], f["times"])
    if min(tiempos) <= ultimo_entrenamiento:
        raise ValueError("Se solapan train.npz y test.npz.")

    inicio = time.perf_counter()
    predicciones = v17.predecir_detalle(x, tiempos)
    informe["tiempo_inferencia_s"] = round(time.perf_counter() - inicio, 2)
    informe["horas_test"] = int(len(tiempos))
    informe["horas_00_utc"] = int((np.array([t[8:10] for t in tiempos]) == "00").sum())

    ids, indices, pixeles = indices_csv(args.datos, tiempos, modelo.grilla.forma)
    for version, ruta in (("v17", args.csv_v17), ("v14", args.csv_v14)):
        if ruta is None:
            continue
        if version not in predicciones:
            raise ValueError(f"El manifiesto no produce {version}; falta la corrección V17.")
        esperado = predicciones[version][indices, pixeles].round(3)
        informe[f"paridad_{version}"] = comparar(ruta, ids, esperado)

    if args.salida_csv is not None:
        exportar_csv(ids, indices, pixeles, predicciones[v17.version], args.salida_csv)
        informe["csv_regenerado"] = {"ruta": str(args.salida_csv), "sha256": sha256(args.salida_csv)}

    estados = [informe[k]["estado"] for k in informe if k.startswith("paridad_")]
    hashes_ok = all(v["coincide"] for v in informe["sha256"].values())
    informe["aprobado"] = hashes_ok and bool(estados) and "falla" not in estados
    return informe


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifiesto", type=Path, default=ROOT / "models" / "cordillera_v17.json")
    parser.add_argument("--datos", type=Path, default=ROOT / "data")
    parser.add_argument("--csv-v17", type=Path)
    parser.add_argument("--csv-v14", type=Path)
    parser.add_argument("--sha-csv-v17", default=SHA_CSV_V17,
                        help="SHA-256 esperado del CSV V17; vacío para no exigirlo")
    parser.add_argument("--sha-csv-v14", default=SHA_CSV_V14_MPS,
                        help="SHA-256 esperado del CSV V14; vacío para no exigirlo")
    parser.add_argument("--salida-csv", type=Path, help="Regenera aquí el CSV con app/modelo_v17.py")
    parser.add_argument("--informe", type=Path, help="Guarda el informe JSON en esta ruta")
    args = parser.parse_args()
    if args.csv_v17 is None and args.csv_v14 is None:
        parser.error("Indica al menos --csv-v17 o --csv-v14.")
    informe = verificar(args)
    texto = json.dumps(informe, indent=2, ensure_ascii=False)
    print(texto)
    if args.informe is not None:
        args.informe.parent.mkdir(parents=True, exist_ok=True)
        args.informe.write_text(texto, encoding="utf-8")
    sys.exit(0 if informe["aprobado"] else 1)


if __name__ == "__main__":
    main()
