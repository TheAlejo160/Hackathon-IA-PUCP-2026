"""Mide por separado las ramas de V23 en los doce tramos de desarrollo."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from train import experimento_v18_bagging as v18
from train import experimento_v23 as v23
from train.diagnosticar_humedad_v18 import mezcla, reconstruir
from train.diagnosticar_v18 import corregir


def rama_promedio(clave, nombre, rama, corte, entrenamientos):
    predicciones = []
    for semilla in v23.semillas_v18(clave, rama):
        stem = f"{clave}-{nombre}-{semilla}"
        registro = entrenamientos[stem]
        if registro["reutilizado"]:
            carpeta, prefijo = v23.PREVIOS[nombre]
            ruta = carpeta / f"{clave[:10]}-{prefijo}-{semilla}.npz"
        else:
            ruta = v23.DESTINO / "cache" / f"{stem}.npz"
        if v18.v17.sha256(ruta) != registro["sha256"] or registro["n_ent"] != corte["n_ent"]:
            raise ValueError(f"La predicción no coincide con el ajuste causal de V23: {ruta}")
        with np.load(ruta, allow_pickle=False) as archivo:
            pred = archivo["pred"]
        if pred.shape != corte["p18"].shape or not np.isfinite(pred).all():
            raise ValueError(f"Mapa de V23 inválido: {ruta}")
        predicciones.append(pred)
    return v18.media_semillas(predicciones[0], predicciones[1:])


def ejecutar(datos):
    inicio = perf_counter()
    ruta_historial = v23.DESTINO / "desarrollo_v23.json"
    historial = json.loads(ruta_historial.read_text(encoding="utf-8"))
    referencia = {(f["corte"], f["tramo"]): f for f in historial["detalle"]}
    if len(referencia) != 12 or len(historial["detalle"]) != 12:
        raise ValueError("Se requieren los doce tramos completos de V23.")
    cortes, tiempos, _, _, _ = reconstruir(datos)
    detalle = {k: [] for k in ("solo_u4_geografica", "solo_u5_ancha", "ambas", "u4_geografica_y_u5_rh")}
    for clave, corte in cortes.items():
        bloque = corte["bloque"]
        originales = corte["ramas"]
        u4 = rama_promedio(clave, "u4geo", "u4", corte, historial["entrenamientos"])
        u5 = rama_promedio(clave, "u5ancha", "u5", corte, historial["entrenamientos"])
        u5_rh = originales["u5"].copy()
        u5_rh[..., 0] = u5[..., 0]
        variantes = {"solo_u4_geografica": {"u4": u4}, "solo_u5_ancha": {"u5": u5},
                     "ambas": {"u4": u4, "u5": u5}, "u4_geografica_y_u5_rh": {"u4": u4, "u5": u5_rh}}
        for variante, cambios in variantes.items():
            ramas = originales | cambios
            pred = corregir(mezcla(bloque["v11"], ramas), ramas["u5"], corte["cero"], corte["h0"], corte["rff"])
            for fila in v23.comparar(bloque, corte["p18"], pred, tiempos):
                if variante == "ambas":
                    previa = referencia[fila["corte"], fila["tramo"]]
                    for clave_modelo in ("v18", "v23"):
                        if not np.isclose(fila[clave_modelo]["skill"], previa[clave_modelo]["skill"], rtol=0, atol=1e-10):
                            raise ValueError("La réplica no reproduce el control y el candidato originales.")
                fila["candidato"] = fila.pop("v23")
                detalle[variante].append(fila)
    resumen = {}
    for variante, filas in detalle.items():
        if len(filas) != 12:
            raise ValueError("Faltan tramos de desarrollo.")
        deltas = [f["delta_skill"] for f in filas]
        resumen[variante] = {
            "ganados_por_signo": sum(d > 0 for d in deltas),
            "ganados_por_margen": sum(d > v18.DELTA_MINIMO for d in deltas),
            "pasan_criterio_completo": sum(v23.pasa(f) for f in filas),
            "delta_minimo": min(deltas), "delta_medio": float(np.mean(deltas)),
        }
    return {
        "etapa": "atribución retrospectiva en desarrollo reutilizado; sin evaluación de abril",
        "desarrollo_v23_sha256": v18.v17.sha256(ruta_historial),
        "segundos": round(perf_counter() - inicio, 2),
        "resumen": resumen,
        "detalle": detalle,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=v18.ROOT / "data")
    parser.add_argument("--salida", type=Path, default=v23.DESTINO / "atribucion_v23.json")
    args = parser.parse_args()
    informe = ejecutar(args.datos.resolve())
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    v18._guardar_json(args.salida, informe)
    print(json.dumps(informe["resumen"], indent=2))
