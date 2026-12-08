"""Reconstruye V17 y V18 causalmente en los cortes con caché de ensamble."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from train import experimento_v17 as v17
from train import experimento_v18_bagging as v18
from train.experimento_v14 import cargar_bloques_hasta_v13


def cargar_ramas(rutas, manifiesto, corte, originales, forma, n_ent):
    promedio = originales.copy()
    for rama in v18.ENTRENADORES:
        adicionales = []
        for semilla in v18.semillas_rama(rama, corte)[1:]:
            nombre = f"{corte}-{rama}-{semilla}"
            ruta = rutas / f"{nombre}.npz"
            registro = manifiesto["entrenamientos"][nombre]
            if registro["n_ent"] != n_ent or registro["ultima_hora_entrenada"] >= corte:
                raise ValueError(f"El ajuste del mapa no es causal: {ruta}")
            if v17.sha256(ruta) != registro["sha256"]:
                raise ValueError(f"El caché no coincide con el registro causal: {ruta}")
            with np.load(ruta, allow_pickle=False) as archivo:
                pred = archivo["pred"]
                if pred.shape != forma:
                    raise ValueError(f"El mapa no coincide con el bloque: {ruta}")
                adicionales.append(pred)
        promedio[rama] = v18.media_semillas(originales[rama], adicionales)
    return promedio


def corregir(pred, u5, cero, h0, rff):
    salida = pred.copy()
    salida[cero] = v17.PESO_H0 * h0 + v17.PESO_U5_H0 * u5[cero]
    salida[~cero] += v17.ALPHA_RFF * np.clip(rff, -1.5 * v17.ESCALAS, 1.5 * v17.ESCALAS)
    salida[..., 0] = np.clip(salida[..., 0], 0, 100)
    return salida


def diagnosticar(datos, experimento, salida, u4_geo=None):
    informe = experimento / "resultados_v18.json"
    contenido_informe = informe.read_bytes()
    registro = json.loads(contenido_informe)
    huellas = registro["sha256"] | registro["sha256_cache_v14"]
    if v18._huellas(v18.ROOT / ruta for ruta in huellas) != huellas:
        raise ValueError("Las fuentes, los datos o los cachés ya no coinciden con la corrida V18.")
    if any(str(ruta.relative_to(v18.ROOT) if ruta.is_relative_to(v18.ROOT) else ruta) not in huellas
           for ruta in (datos / "train.npz", datos / "static.npz")):
        raise ValueError("Se requieren los datos oficiales usados en la corrida V18.")
    cortes = {fila["corte"] for fila in registro["detalle"] if fila["bagging"] is not None}
    if not cortes:
        raise ValueError("El informe V18 aún no tiene cortes medidos.")
    historico = {
        (fila["corte"], fila["tramo"]): fila
        for fila in v18._leer_json(v18.INFORME_V14)["detalle"][v18.PERFIL_V14]
        if not fila["adicional"]
    }
    g, terreno, tiempos, x, horas, y, bloques = cargar_bloques_hasta_v13(
        datos, *v18.CACHES[:2], False,
    )
    gfs, ns, ew = v17.preparar_gfs(g, x)
    tendencia = gfs - v17.interpolar_paso(g, x[:, 0])
    v10, expertos, disponibles = v17.cargar_predicciones_v10(tiempos, y, v18.CACHES[0])
    filas = []
    for bloque in bloques:
        corte, idx = bloque["corte"], bloque["idx"]
        if corte not in cortes or not bloque["evaluar"]:
            continue
        anteriores = tiempos < corte
        n_ent = int(anteriores.sum())
        ramas, base, _ = v18._control_v14(
            bloque, v18._rutas_v14(v18.CACHES, corte), n_ent, historico,
        )
        promedio = cargar_ramas(experimento / "cache", registro, corte, ramas, base.shape, n_ent)
        bagging = v18.mezclar_v14(bloque["v11"], promedio)
        rff_modelo = v17.ajustar_rff(
            np.flatnonzero(anteriores & disponibles & (horas > 0)),
            horas, y, terreno, gfs, ns, ew, tendencia, v10, expertos,
        )
        h0_modelo = v17.ajustar_h0(np.flatnonzero(anteriores), horas, y, gfs, ns, ew)
        cero = horas[idx] == 0
        h0 = v17.predecir_h0(idx[cero], gfs, ns, ew, h0_modelo)
        rff = v17.predecir_rff(
            idx[~cero], horas, terreno, gfs, ns, ew, tendencia, v10, expertos, rff_modelo,
        )
        pred17 = corregir(base, ramas["u5"], cero, h0, rff)
        pred18 = corregir(bagging, promedio["u5"], cero, h0, rff)
        comparacion_geo = {}
        if u4_geo is not None:
            bagging_geo = v18.mezclar_v14(bloque["v11"], promedio | {"u4": u4_geo[corte]})
            pred_geo = corregir(bagging_geo, promedio["u5"], cero, h0, rff)
            comparacion_geo = {
                fila["tramo"]: fila for fila in v18.evaluar_tramos(bloque, pred18, pred_geo)
            }
        for fila in v18.evaluar_tramos(bloque, pred17, pred18):
            fila["v17"] = fila.pop("v14")
            fila["v18"] = fila.pop("bagging")
            if fila["tramo"] in comparacion_geo:
                comparada = comparacion_geo[fila["tramo"]]
                fila["u4_geografica"] = comparada["bagging"]
                fila["delta_geo_vs_v18"] = comparada["delta_skill"]
                fila["delta_rmse_geo_relativo"] = comparada["delta_rmse_relativo"]
            filas.append(fila)
            print(f"{corte} · {fila['tramo']} · Δ V18−V17 {fila['delta_skill']:+.8f}", flush=True)

    if {fila["corte"] for fila in filas} != cortes:
        raise ValueError("Faltan bloques para reproducir el resultado de V18.")
    salida.parent.mkdir(parents=True, exist_ok=True)
    reporte = {
        "etapa": "desarrollo reutilizado",
        "referencia_v18_sha256": hashlib.sha256(contenido_informe).hexdigest(),
        "cortes": sorted(cortes),
        "detalle": filas,
    }
    v18._guardar_json(salida, reporte)
    return reporte


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=v18.ROOT / "data")
    parser.add_argument("--experimento", type=Path, default=v18.SALIDAS / "experimentos_v18_mps")
    parser.add_argument(
        "--salida", type=Path, default=v18.SALIDAS / "experimentos_v19_base_v18_mps/diagnostico_v18.json",
    )
    args = parser.parse_args()
    diagnosticar(args.datos.resolve(), args.experimento, args.salida)
