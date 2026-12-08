"""Exporta V26 (apilado por canal de U4/U4geo y U5/U5ancha) sin aprobación del gate.

Regla del propietario (8 dic): cada candidato evaluado genera su CSV, apruebe o no.
V26 ganó 12/12 por signo con origen rodante, pero pasó 11/12 (23 jun, viento ≥8 m/s +0,50 %)
y el IC95 del 16 de abril en horario CSV incluyó cero. Reutiliza los estados finales
verificados de la exportación V25; no entrena.

    python -m train.exportar_v26_autorizado [--alfas-v25]   # --alfas-v25: control de paridad con V25
"""
import argparse
import json
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from app.modelo_v17 import ModeloV17, DESTINO_V25
from train import exportar_v23
from train import experimento_v18_bagging as v18
from train.experimento_v26_apilado import DESTINO as DESTINO_EXPERIMENTO

RESULTADOS = DESTINO_EXPERIMENTO / "resultados_v26.json"
DESTINO = v18.SALIDAS / "candidato_v26_mps"
ALFAS_V25 = {"a4": [1, 1, 1, 1], "a5": [1, 1, 0, 0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alfas-v25", action="store_true", help="Reproduce V25 y compara su SHA-256.")
    parser.add_argument("--experimento", help="Nombre de un resultado de train.apilar (p. ej. v26h).")
    args = parser.parse_args()
    datos = v18.ROOT / "data"
    global RESULTADOS, DESTINO
    nombre = "v26"
    if args.experimento:
        nombre = args.experimento
        RESULTADOS = v18.SALIDAS / f"experimentos_{nombre}_mps" / f"resultados_{nombre}.json"
        DESTINO = v18.SALIDAS / f"candidato_{nombre}_mps"
    informe = v18._leer_json(RESULTADOS)
    if args.alfas_v25:
        alfas = ALFAS_V25
    elif args.experimento:
        pesos = informe["resumen"]["pesos_finales"]
        if not {"u4geo", "u5ancha"} <= set(pesos) <= {"u4geo", "u5ancha", "u5vect", "u5vapor"}:
            raise ValueError(f"Miembros no integrables: {sorted(pesos)}")
        alfas = {"a4": pesos["u4geo"], "a5": pesos["u5ancha"]}
        extras = {m: a for m, a in pesos.items() if m not in ("u4geo", "u5ancha") and np.any(np.asarray(a))}
    else:
        alfas = informe["resumen"]["alfa_final"]
    modelo = ModeloV17.desde_v26(alfas)
    if args.experimento:
        from train.miembros_test import DESTINO as MIEMBROS_DESTINO, mapas_test
        for m, a in extras.items():
            modelo.extras.append(("u5", a, mapas_test(m), exportar_v23.cargar_test(datos)[1]))
            alfas[m] = a
    x, tiempos = exportar_v23.cargar_test(datos)
    if args.alfas_v25:
        esperado = v18._leer_json(DESTINO_V25 / "verificacion_v25.json")["csv_sha256"]
        with TemporaryDirectory() as carpeta:
            salida = Path(carpeta) / "control.csv"
            exportar_v23._predecir_csv(modelo, datos, salida, x, tiempos)
            obtenido = v18.v17.sha256(salida)
        print(json.dumps({"paridad_v25": obtenido == esperado, "sha256": obtenido, "esperado": esperado}))
        return
    DESTINO.mkdir(parents=True, exist_ok=True)
    csv = DESTINO / f"submission_{nombre}.csv"
    if csv.exists():
        raise FileExistsError(csv)
    control = exportar_v23._predecir_csv(modelo, datos, csv, x, tiempos)
    hash_csv = v18.v17.sha256(csv)
    v18._guardar_json(DESTINO / f"verificacion_{nombre}.json", {
        "version": modelo.version, "id_modelo": modelo.id_modelo, "alfas": alfas,
        "fecha_utc": datetime.now(timezone.utc).isoformat(), "csv_sha256": hash_csv,
        "verificacion_csv": control, "resultado_causal_sha256": v18.v17.sha256(RESULTADOS),
        "sha256": modelo.hashes, "aprobado_por_gate": informe["resumen"]["aprobado"],
        "resumen_gate": {k: v for k, v in informe["resumen"].items() if k not in ("alfa_final", "pesos_finales")},
    })
    print(f"{csv} | SHA-256 {hash_csv}", flush=True)


if __name__ == "__main__":
    main()
