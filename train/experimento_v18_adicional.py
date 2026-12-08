"""Completa el control V17–V18 para el corte causal adicional del 23 de junio."""
import argparse
import fcntl
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from train import experimento_v17 as v17
from train import experimento_v18_bagging as v18
from train.afinar_viento import CORTE_ADICIONAL
from train.continuar_u4_geografica import publicar
from train.diagnosticar_v18 import corregir
from train.experimento_v14 import cargar_bloques_hasta_v13

DESTINO = v18.SALIDAS / "experimentos_v18_junio23_mps"


def rutas_adicional():
    v12, v13, v14 = v18.CACHES
    sufijo = f"{CORTE_ADICIONAL}-adicional"
    u2 = v12 / f"unet-U2_unet32_extremos-{CORTE_ADICIONAL}.npz"
    return {
        "u2": u2 if u2.is_file() else v13 / f"unet-U2_unet32_extremos-{sufijo}.npz",
        "u3": v12 / f"unet-U3_unet24_anclado-{sufijo}.npz",
        "u4": v13 / f"unet-U4_sat_viento-{sufijo}.npz",
        "u5": v14 / f"unet-U5_geo-{sufijo}.npz",
        "m1": v14 / f"m1-analog-{sufijo}.npz",
    }


def preparar(datos, destino):
    inicio = perf_counter()
    g, terreno, t, x, h, y, bloques = cargar_bloques_hasta_v13(datos, *v18.CACHES[:2], True)
    bloque = next(b for b in bloques if b["corte"] == CORTE_ADICIONAL and b["adicional"])
    idx = bloque["idx"]
    anteriores = t < CORTE_ADICIONAL
    n_ent = int(anteriores.sum())
    if n_ent != 2743 or len(idx) != 192 or bloque["control"].any() or not np.all(t[1:] > t[:-1]):
        raise ValueError("Las horas del corte adicional no coinciden con el control histórico.")

    rutas = rutas_adicional()
    filas_v14 = v18._leer_json(v18.INFORME_V14)["detalle"][v18.PERFIL_V14]
    historico = {(f["corte"], f["tramo"]): f for f in filas_v14 if f["adicional"]}
    originales, base, _ = v18._control_v14(bloque, rutas, n_ent, historico)
    historia_v18 = v18._leer_json(v18.SALIDAS / "experimentos_v18_mps/resultados_v18.json")
    huellas = historia_v18["sha256"] | historia_v18["sha256_cache_v14"]
    if v18._huellas(v18.ROOT / ruta for ruta in huellas) != huellas:
        raise ValueError("La referencia congelada de V18 cambió.")
    for nombre in ("train.npz", "static.npz"):
        ruta = datos / nombre
        clave = str(ruta.relative_to(v18.ROOT) if ruta.is_relative_to(v18.ROOT) else ruta)
        if clave not in huellas:
            raise ValueError(f"Falta el archivo oficial de referencia: {nombre}")
    mapa_adicional = v18.CACHES[0] / f"mapas-{CORTE_ADICIONAL}-{v18.FIN_OFICIAL}.npz"
    huellas |= v18._huellas((Path(__file__), Path(__file__).with_name("diagnosticar_v18.py"),
                            Path(__file__).with_name("experimento_v17.py"), mapa_adicional, *rutas.values()))
    huella_referencia = v17.sha256(v18.INFORME_V14)
    print(f"{CORTE_ADICIONAL}: control V14 reproducido, {n_ent} horas de ajuste y {len(idx)} de evaluación.", flush=True)

    cache = destino / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    dispositivo = v18._mps()
    entrada = g, terreno, x, h, y[:n_ent], t
    promedio = originales.copy()
    entrenamientos = {}
    indice = len(v18.VENTANAS)
    for rama, entrenador in v18.ENTRENADORES.items():
        original, salto = v18.SEMILLAS[rama]
        nuevas = []
        for desplazamiento in v18.DESPLAZAMIENTOS:
            semilla = original + indice * salto + desplazamiento
            ruta = cache / f"{CORTE_ADICIONAL}-{rama}-{semilla}.npz"
            firma = json.dumps([huellas, str(torch.__version__), CORTE_ADICIONAL, rama, semilla], sort_keys=True)
            pred, costo = v18._cache_causal(ruta, entrenador, entrada, idx, CORTE_ADICIONAL,
                                           semilla, dispositivo, firma)
            if costo["n_ent"] != n_ent:
                raise ValueError(f"Número inesperado de horas de ajuste: {ruta}")
            entrenamientos[ruta.stem] = dict(costo, sha256=v17.sha256(ruta), ultima_hora_entrenada=str(t[n_ent - 1]))
            v18._guardar_json(destino / "avance.json", entrenamientos)
            nuevas.append(pred)
        promedio[rama] = v18.media_semillas(originales[rama], nuevas)

    gfs, ns, ew = v17.preparar_gfs(g, x)
    tendencia = gfs - v17.interpolar_paso(g, x[:, 0])
    v10, expertos, presentes = v17.cargar_predicciones_v10(t, y, v18.CACHES[0])
    h0_modelo = v17.ajustar_h0(np.flatnonzero(anteriores), h, y, gfs, ns, ew)
    rff_modelo = v17.ajustar_rff(np.flatnonzero(anteriores & presentes & (h > 0)),
                               h, y, terreno, gfs, ns, ew, tendencia, v10, expertos)
    cero = h[idx] == 0
    h0 = v17.predecir_h0(idx[cero], gfs, ns, ew, h0_modelo)
    rff = v17.predecir_rff(idx[~cero], h, terreno, gfs, ns, ew, tendencia, v10, expertos, rff_modelo)
    pred17 = corregir(base, originales["u5"], cero, h0, rff)
    ensamble = v18.mezclar_v14(bloque["v11"], promedio)
    pred18 = corregir(ensamble, promedio["u5"], cero, h0, rff)
    filas = v18.evaluar_tramos(bloque, pred17, pred18)
    historico_v17 = v18._leer_json(v18.SALIDAS / "experimentos_v17_rff_mps/resultados_v17.json")["detalle"]
    control_v17 = {f["tramo"]: f["v17"] for f in historico_v17 if f["corte"] == CORTE_ADICIONAL}
    for fila in filas:
        fila["v17"] = fila.pop("v14")
        fila["v18"] = fila.pop("bagging")
        if not np.isclose(fila["v17"]["skill"], control_v17[fila["tramo"]], rtol=0, atol=1e-10):
            raise ValueError("No se reprodujo el score histórico de V17.")
        print(f"{fila['tramo']}: Δ V18−V17 {fila['delta_skill']:+.8f}", flush=True)
    return {
        "etapa": "desarrollo reutilizado y solapado con el control del 16 de junio",
        "referencia_v18_sha256": v17.sha256(v18.SALIDAS / "experimentos_v18_mps/resultados_v18.json"),
        "referencia_v14_sha256": huella_referencia,
        "cortes": [CORTE_ADICIONAL],
        "entrenamientos": entrenamientos,
        "fuentes_sha256": huellas,
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v18.ROOT, text=True).strip(),
        "segundos": round(perf_counter() - inicio, 2),
        "detalle": filas,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=v18.ROOT / "data")
    parser.add_argument("--destino", type=Path, default=DESTINO)
    parser.add_argument("--publicar-main", action="store_true")
    args = parser.parse_args()
    args.destino.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with (args.destino / ".ejecucion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        informe = args.destino / "diagnostico_v18.json"
        reporte = v18._leer_json(informe) if informe.exists() else preparar(args.datos.resolve(), args.destino)
        v18._guardar_json(informe, reporte)
        if args.publicar_main:
            publicar(reporte, "comparación V17–V18 · 23 de junio")
