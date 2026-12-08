"""Ajusta los estados compartidos con V23 y exporta V25 tras la aprobación causal."""

import argparse
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from app.calibracion import describir_relieve
from app.modelo import ROOT
from app.modelo_v17 import (
    CORRECCION_V17, DESTINO_V25, ESTADOS_V18, PESOS_V10, PESOS_V11, PESOS_V14,
    SEMILLAS_V23, VERIFICACION_V18, ModeloV17, rutas_estados_v23, sha256,
)
from train import experimento_v18_bagging as v18
from train import exportar_v23
from train.calibrar_residuos import cargar
from train.experimento_u4_geografica import mapa_sinoptico
from train.experimento_v22_u5_ancha import ANCHO
from train.experimento_v25 import CANALES_U5, DESTINO as DESTINO_EXPERIMENTO
from train.sectorizar import FIN_OFICIAL

RESULTADOS = DESTINO_EXPERIMENTO / "resultados_v25.json"


def exigir_aprobacion(ruta):
    mensaje = f"V25 requiere resumen.aprobado = true en {ruta}."
    try:
        informe = v18._leer_json(ruta)
    except (FileNotFoundError, json.JSONDecodeError) as error:
        raise ValueError(mensaje) from error
    resumen = informe.get("resumen") if isinstance(informe, dict) else None
    if not isinstance(resumen, dict) or resumen.get("aprobado") is not True:
        raise ValueError(mensaje)


def exportar(destino):
    exigir_aprobacion(RESULTADOS)
    dispositivo = v18._mps()
    torch.set_num_threads(4)
    destino = Path(destino).resolve()
    destino.mkdir(parents=True, exist_ok=True)
    # V23 usa este mismo bloqueo cuando comparte la carpeta de estados.
    with (destino / ".exportacion_v23.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _exportar(ROOT / "data", destino, dispositivo)


def _exportar(datos, destino, dispositivo):
    csv = destino / "submission_v25.csv"
    verificacion = destino / "verificacion_v25.json"
    if csv.exists() or verificacion.exists():
        raise FileExistsError(f"Ya existe una exportación V25 en {destino}.")

    x, tiempos = exportar_v23.cargar_test(datos)
    hash_control = exportar_v23.verificar_control_v18(datos, x, tiempos)
    carga = (datos / n for n in ("train.npz", "static.npz", "test.npz", "sample_submission.csv"))
    # La firma de los estados debe coincidir con V23. El gate V25 solo identifica la exportación.
    resultado_v23 = (exportar_v23.RESULTADOS,) if exportar_v23.RESULTADOS.is_file() else ()
    insumos_estados = v18._huellas((
        *carga, PESOS_V10, PESOS_V11, PESOS_V14, CORRECCION_V17,
        *resultado_v23, VERIFICACION_V18, *ESTADOS_V18, *exportar_v23.FUENTES,
    ))
    insumos_v25 = v18._huellas((RESULTADOS, Path(__file__).resolve(), ROOT / "train/experimento_v25.py"))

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
        exportar_v23._estado_final(ruta, entrada, dispositivo, estado_v14, mapa, insumos_estados)
    del entrada, x_ent, y_ent

    modelo = ModeloV17(destino_v25=destino)
    with TemporaryDirectory(prefix=".v25-", dir=destino) as carpeta:
        temporal = Path(carpeta)
        salida = temporal / csv.name
        control = exportar_v23._predecir_csv(modelo, datos, salida, x, tiempos)
        hash_csv = sha256(salida)
        huellas = insumos_estados | insumos_v25 | v18._huellas(rutas)
        huellas[str(VERIFICACION_V18.with_name("submission_v18.csv").relative_to(ROOT))] = hash_control
        huellas[str(csv.relative_to(ROOT) if csv.is_relative_to(ROOT) else csv)] = hash_csv
        v18._guardar_json(temporal / verificacion.name, {
            "version": modelo.version, "id_modelo": modelo.id_modelo, "dispositivo": str(dispositivo),
            "torch": str(torch.__version__), "numpy": np.__version__,
            "horas_entrenamiento": len(t_ent), "horas_test": len(tiempos),
            "semillas": {**{rama: v18.semillas_rama(rama) for rama in ("u2", "u3", "u5")}, **SEMILLAS_V23},
            "ancho_u5": ANCHO, "canales_u5_ancha": CANALES_U5,
            "sha256": huellas, "csv_sha256": hash_csv, "verificacion_csv": control,
            "control_v18": {"identico": True, "csv_sha256": hash_control},
        })
        salida.replace(csv)
        (temporal / verificacion.name).replace(verificacion)
    print(f"{csv} | SHA-256 {hash_csv}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destino", type=Path, default=DESTINO_V25,
                        help="Carpeta para estados, CSV y verificación V25. Usa la de V23 para compartir estados.")
    args = parser.parse_args()
    try:
        exportar(args.destino)
    except (OSError, ValueError, RuntimeError, AssertionError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
