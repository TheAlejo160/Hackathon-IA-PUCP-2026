"""V23: V18 con U4 geográfica y U5 ancha, comparado en pareja contra V18.

U4 geográfica corrige la inversión norte–sur del remuestreo por índices de U4
(train.experimento_u4_geografica). U5 ancha sube la capacidad de U5 a 48/64 canales
(train.experimento_v22_u5_ancha). Ambos pilotos ganaron por signo en junio y su suma pasó
+0,0005 en los cinco tramos de junio, así que se congela la combinación y se mide así:

1. ``--fase desarrollo``: doce tramos de los cinco cortes, mismas semillas que V18.
2. ``--fase independiente``: bloque del 16 de abril al 1 de mayo, nunca usado para elegir
   estos cambios. V11 y la corrección V17 no existen causalmente allí, así que la comparación
   pareada usa V10 causal como base y solo difiere en U4/U5 (igual que en V18 vs V23).
3. ``--fase decidir``: aplica PROTOCOLO y escribe ``resultados_v23.json``.
"""
import argparse
import fcntl
import json
import subprocess
from functools import partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from train import experimento_v13 as v13
from train import experimento_v18_bagging as v18
from train.diagnosticar_humedad_v18 import EXPERIMENTOS, mezcla, reconstruir
from train.diagnosticar_v18 import corregir
from train.experimento_u4_geografica import U4Geografica, mapa_sinoptico
from train.experimento_v14 import cargar_bloques_hasta_v13, entrenar_u5_geo
from train.experimento_v22_u5_ancha import ANCHO

S = v18.SALIDAS
DESTINO = S / "experimentos_v23_mps"
PREVIOS = {"u4geo": (S / "experimentos_u4_geografica_mps" / "cache", "u4-geo"),
           "u5ancha": (S / "experimentos_v22_u5_ancha_mps" / "cache", "u5ancha")}
CORTE_INDEPENDIENTE = "2024041600"
EXTREMOS = ("RH_seca", "RH_saturada", "rapidez_viento_intenso")
PROTOCOLO = {
    "declarado": "2026-12-08 10:30 Lima, antes de entrenar los cortes de mayo, el 23 de junio y abril",
    "cambio": {"u4": "remuestreo geográfico", "u5": ANCHO, "resto": "idéntico a V18"},
    "semillas": "las tres de V18 en cada corte y rama (original, +10 000, +20 000)",
    "desarrollo": "12 tramos con Δskill > +0,0005 frente a V18; RMSE relativo por canal y en RH seca, "
                  "RH saturada y rapidez ≥8 m/s ≤ +0,5 %",
    "independiente": "16 abr–1 may 2024, horario CSV y todas las horas: Δskill > 0, límite inferior "
                     "del intervalo bootstrap 95 % por días > 0 y regresión por canal ≤ +0,5 %",
    "delta_minimo": v18.DELTA_MINIMO, "regresion_maxima": v18.REGRESION_MAXIMA,
}


def entrenar_u4_geo(*args, mapa, **kwargs):
    with patch.object(v13, "UNetV13SatViento", partial(U4Geografica, mapa=mapa)):
        return v13.entrenar_u4_sat_viento(*args, **kwargs)


def entrenadores(datos):
    with np.load(datos / "static.npz", allow_pickle=False) as st:
        mapa = mapa_sinoptico(*(st[k] for k in ("gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons")))
    return {"u4geo": partial(entrenar_u4_geo, mapa=mapa), "u5ancha": partial(entrenar_u5_geo, **ANCHO),
            "u4": v13.entrenar_u4_sat_viento, "u5": entrenar_u5_geo}


def semillas_v18(clave, rama):
    """Semillas de V18 en el corte, deducidas de sus cachés (la original es la menor − 10 000)."""
    extra = sorted(int(p.stem.rsplit("-", 1)[1])
                   for p in (EXPERIMENTOS[clave] / "cache").glob(f"{clave[:10]}-{rama}-*.npz"))
    if len(extra) != 2 or extra[1] - extra[0] != 10_000:
        raise ValueError(f"Semillas V18 inesperadas en {clave} {rama}: {extra}")
    return (extra[0] - 10_000, *extra)


def obtener(clave, nombre, semilla, entrenador, entrada, idx, n_ent, dispositivo, costos):
    """Mapa causal de una semilla: reutiliza el piloto si existe, si no entrena en MPS."""
    corte = clave[:10]
    if nombre in PREVIOS and not clave.endswith("a"):
        carpeta, prefijo = PREVIOS[nombre]
        previo = carpeta / f"{corte}-{prefijo}-{semilla}.npz"
        if previo.is_file():
            with np.load(previo, allow_pickle=False) as archivo:
                pred, costo = archivo["pred"], json.loads(str(archivo["costo"]))
            if costo["n_ent"] != n_ent or pred.shape != (len(idx), entrada[4].shape[1], 4):
                raise ValueError(f"Caché del piloto no causal o incompatible: {previo}")
            costos[f"{clave}-{nombre}-{semilla}"] = dict(costo, sha256=v18.v17.sha256(previo), reutilizado=True)
            return pred
    ruta = DESTINO / "cache" / f"{clave}-{nombre}-{semilla}.npz"
    firma = json.dumps([clave, nombre, semilla, str(torch.__version__), PROTOCOLO["cambio"]], sort_keys=True)
    pred, costo = v18._cache_causal(ruta, entrenador, entrada, idx, corte, semilla, dispositivo, firma)
    if costo["n_ent"] != n_ent:
        raise ValueError(f"Horas de ajuste inesperadas: {ruta}")
    costos[ruta.stem] = dict(costo, sha256=v18.v17.sha256(ruta), reutilizado=False)
    v18._guardar_json(DESTINO / "avance.json", costos)
    return pred


def intervalo_dias(ref, cand, wrf, clima, mascara, dias, n=2000):
    """IC 95 % bootstrap por días de Δskill = skill(cand) − skill(ref)."""
    wrf, clima, dias = wrf[mascara], clima[mascara], dias[mascara]
    rc = np.sqrt(np.mean((clima - wrf) ** 2, axis=(0, 1), dtype=np.float64))
    unicos = np.unique(dias)
    sse = {k: np.stack([((p[mascara][dias == u] - wrf[dias == u]) ** 2).sum((0, 1), dtype=np.float64)
                        for u in unicos]) for k, p in (("ref", ref), ("cand", cand))}
    celdas = np.array([(dias == u).sum() for u in unicos]) * wrf.shape[1]
    rng = np.random.default_rng(0)
    deltas = []
    for _ in range(n):
        k = rng.integers(0, len(unicos), len(unicos))
        r_ref = np.sqrt(sse["ref"][k].sum(0) / celdas[k].sum())
        r_cand = np.sqrt(sse["cand"][k].sum(0) / celdas[k].sum())
        deltas.append(float(((r_ref - r_cand) / rc).mean()))
    return [round(v, 8) for v in np.percentile(deltas, [2.5, 97.5])]


def comparar(bloque, ref, cand, tiempos):
    dias = np.array([s[:8] for s in tiempos[bloque["idx"]]])
    csv = bloque["horas"] % 3 == 0
    mascaras = dict(zip(v18.TRAMOS, (csv, csv & bloque["control"], np.ones(len(csv), dtype=bool))))
    filas = []
    for fila in v18.evaluar_tramos(bloque, ref, cand):
        fila["v18"], fila["v23"] = fila.pop("v14"), fila.pop("bagging")
        fila["extremos_rmse_relativo"] = {
            e: round(fila["v23"]["extremos"][e]["rmse"] / fila["v18"]["extremos"][e]["rmse"] - 1, 6)
            for e in EXTREMOS}
        fila["ic95_dias"] = intervalo_dias(ref, cand, bloque["y"], bloque["clima"],
                                           mascaras[fila["tramo"]], dias)
        filas.append(fila)
        print(f"{bloque['corte']} · {fila['tramo']} · Δ V23−V18 {fila['delta_skill']:+.8f} "
              f"IC95 {fila['ic95_dias']}", flush=True)
    return filas


def desarrollo(datos):
    cortes, t, x, h, (g, terreno, y) = reconstruir(datos)
    funciones, dispositivo = entrenadores(datos), v18._mps()
    costos, filas = {}, []
    for clave, c in cortes.items():
        idx, n_ent = c["bloque"]["idx"], c["n_ent"]
        entrada = g, terreno, x, h, y[:n_ent], t
        nuevas = {}
        for nombre, rama in (("u4geo", "u4"), ("u5ancha", "u5")):
            preds = [obtener(clave, nombre, s, funciones[nombre], entrada, idx, n_ent, dispositivo, costos)
                     for s in semillas_v18(clave, rama)]
            nuevas[rama] = v18.media_semillas(preds[0], preds[1:])
        v11 = c["bloque"]["v11"]
        p18 = corregir(mezcla(v11, c["ramas"]), c["ramas"]["u5"], c["cero"], c["h0"], c["rff"])
        if not np.allclose(p18, c["p18"], atol=1e-4):
            raise ValueError(f"No se reprodujo V18 en {clave}.")
        ramas = c["ramas"] | nuevas
        p23 = corregir(mezcla(v11, ramas), ramas["u5"], c["cero"], c["h0"], c["rff"])
        filas += comparar(c["bloque"], c["p18"], p23, t)
    return {"fase": "desarrollo reutilizado (12 tramos)", "entrenamientos": costos, "detalle": filas}


def independiente(datos):
    g, terreno, t, x, h, y, bloques = cargar_bloques_hasta_v13(datos, *v18.CACHES[:2], False)
    bloque = next(b for b in bloques if b["corte"] == CORTE_INDEPENDIENTE)
    idx, n_ent = bloque["idx"], int(np.searchsorted(t, CORTE_INDEPENDIENTE))
    funciones, dispositivo = entrenadores(datos), v18._mps()
    entrada = g, terreno, x, h, y[:n_ent], t
    costos, ramas = {}, {}
    for nombre, rama in (("u4", "u4"), ("u4geo", "u4"), ("u5", "u5"), ("u5ancha", "u5")):
        preds = [obtener(CORTE_INDEPENDIENTE + "i", nombre, s, funciones[nombre], entrada, idx, n_ent,
                         dispositivo, costos)
                 for s in v18.semillas_rama(rama, CORTE_INDEPENDIENTE)]
        ramas[nombre] = v18.media_semillas(preds[0], preds[1:])
    base = bloque["v11"]  # V10 causal: el corte aún no tiene historia para V11.
    neutras = dict.fromkeys(v18.PESOS, base)
    ref = mezcla(base, neutras | {"u4": ramas["u4"], "u5": ramas["u5"]})
    cand = mezcla(base, neutras | {"u4": ramas["u4geo"], "u5": ramas["u5ancha"]})
    return {"fase": "independiente (16 abr–1 may 2024, base V10 causal, sin corrección V17)",
            "entrenamientos": costos, "detalle": comparar(bloque, ref, cand, t)}


def pasa(fila, exigir_ic=False):
    ok = (fila["delta_skill"] > (0.0 if exigir_ic else v18.DELTA_MINIMO)
          and max(fila["delta_rmse_relativo"].values()) <= v18.REGRESION_MAXIMA)
    if exigir_ic:
        return ok and fila["ic95_dias"][0] > 0
    return ok and max(fila["extremos_rmse_relativo"].values()) <= v18.REGRESION_MAXIMA


def decidir():
    dev = v18._leer_json(DESTINO / "desarrollo_v23.json")
    ind = v18._leer_json(DESTINO / "independiente_v23.json")
    tramos_ind = [f for f in ind["detalle"] if f["tramo"] in ("horario CSV", "todas las horas")]
    resumen = {
        "tramos_desarrollo": len(dev["detalle"]),
        "desarrollo_aprobados": sum(map(pasa, dev["detalle"])),
        "delta_minimo_desarrollo": min(f["delta_skill"] for f in dev["detalle"]),
        "independiente_aprobado": all(pasa(f, exigir_ic=True) for f in tramos_ind),
    }
    resumen["aprobado"] = (resumen["tramos_desarrollo"] == 12 and resumen["desarrollo_aprobados"] == 12
                           and resumen["independiente_aprobado"])
    return {"protocolo": PROTOCOLO, "resumen": resumen,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v18.ROOT, text=True).strip()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase", choices=("desarrollo", "independiente", "decidir"), required=True)
    parser.add_argument("--datos", type=Path, default=v18.ROOT / "data")
    args = parser.parse_args()
    (DESTINO / "cache").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.fase == "decidir":
        informe = decidir()
        v18._guardar_json(DESTINO / "resultados_v23.json", informe)
        print(json.dumps(informe["resumen"], indent=1))
        return
    with (DESTINO / f".{args.fase}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inicio = perf_counter()
        informe = (desarrollo if args.fase == "desarrollo" else independiente)(args.datos.resolve())
        informe |= {"protocolo": PROTOCOLO, "segundos": round(perf_counter() - inicio, 1)}
        v18._guardar_json(DESTINO / f"{args.fase}_v23.json", informe)


if __name__ == "__main__":
    main()
