"""Piloto causal sobre V18: remuestreo geográfico de los rasgos sinópticos de U4."""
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
from torch.nn import functional as F

from train import experimento_v13 as v13
from train import experimento_v18_bagging as v18
from train.diagnosticar_v18 import diagnosticar
from train.experimento_v14 import cargar_bloques_hasta_v13

BASE = v18.SALIDAS / "experimentos_v19_base_v18_mps"
DESTINO = v18.SALIDAS / "experimentos_u4_geografica_mps"


def mapa_sinoptico(gfs_lats, gfs_lons, wrf_lats, wrf_lons):
    """Interpola GFS en los centros de celdas WRF tras dos piscinas 2×2."""
    lat = wrf_lats[:len(wrf_lats) // 4 * 4].reshape(-1, 4).mean(axis=1)
    lon = wrf_lons[:len(wrf_lons) // 4 * 4].reshape(-1, 4).mean(axis=1)
    norte = np.interp(lat, gfs_lats[::-1], np.arange(len(gfs_lats))[::-1])
    este = np.interp(lon, gfs_lons, np.arange(len(gfs_lons)))
    y, x = np.meshgrid(norte, este, indexing="ij")
    i = np.minimum(y.astype(int), len(gfs_lats) - 2)
    j = np.minimum(x.astype(int), len(gfs_lons) - 2)
    dy, dx = y - i, x - j
    base = i * len(gfs_lons) + j
    indices = np.stack((base, base + 1, base + len(gfs_lons), base + len(gfs_lons) + 1))
    pesos = np.stack(((1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx))
    return indices, pesos.astype(np.float32)


class U4Geografica(v13.UNetV13SatViento):
    def __init__(self, *args, mapa, **kwargs):
        super().__init__(*args, **kwargs)
        indices, pesos = mapa
        self.register_buffer("indices_sinopticos", torch.from_numpy(indices.reshape(-1)), persistent=False)
        self.register_buffer("pesos_sinopticos", torch.from_numpy(pesos), persistent=False)

    def remuestrear(self, campo):
        vecinos = campo.flatten(2).index_select(2, self.indices_sinopticos)
        return (vecinos.reshape(*campo.shape[:2], *self.pesos_sinopticos.shape)
                * self.pesos_sinopticos).sum(dim=2)

    def forward(self, x_fino, x_gfs):
        micro = self.microclima.expand(x_fino.shape[0], -1, -1, -1)
        f1 = self.e1(torch.cat((x_fino, micro), dim=1))
        f2 = self.e2(F.avg_pool2d(f1, 2))
        p2 = F.avg_pool2d(f2, 2)
        sin = self.remuestrear(self.sinoptico(x_gfs))
        b = self.cuello(torch.cat((p2, sin), dim=1))
        u2 = F.interpolate(b, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.d2(torch.cat((u2, f2), dim=1))
        u1 = F.interpolate(u2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.d1(torch.cat((u1, f1), dim=1))
        return self.salida(u1), self.regimen(u1)


def pasa_piloto(filas):
    esperados = {(corte, tramo) for corte in v18.CORTES for tramo in v18.TRAMOS_POR_CORTE[corte]}
    claves = {(fila["corte"], fila["tramo"]) for fila in filas}
    if claves != esperados or len(filas) != len(esperados):
        return False
    acompanamientos = ("RH_seca", "RH_saturada", "rapidez_viento_intenso")
    return all(
        fila["delta_geo_vs_v18"] > v18.DELTA_MINIMO
        and all(delta <= v18.REGRESION_MAXIMA for delta in fila["delta_rmse_geo_relativo"].values())
        and all(
            fila["u4_geografica"]["extremos"][clave]["rmse"]
            <= (1 + v18.REGRESION_MAXIMA) * fila["v18"]["extremos"][clave]["rmse"]
            for clave in acompanamientos if clave in fila["v18"]["extremos"]
        )
        for fila in filas
    )


def ejecutar(datos, base, destino):
    inicio = perf_counter()
    informe_base = base / "resultados_v18.json"
    registro = v18._leer_json(informe_base)
    if (registro["resumen"]["estado"] != "medido"
            or tuple(registro["configuracion"]["cortes"]) != v18.CORTES
            or registro["resumen"]["tramos_medidos"] != sum(map(len, v18.TRAMOS_POR_CORTE.values()))):
        raise ValueError("V18 aún no tiene los dos cortes comparables terminados.")
    huellas_base = registro["sha256"] | registro["sha256_cache_v14"]
    if v18._huellas(v18.ROOT / ruta for ruta in huellas_base) != huellas_base:
        raise ValueError("La referencia V18 cambió desde el ajuste causal.")
    fuentes = (Path(__file__), Path(__file__).with_name("diagnosticar_v18.py"), informe_base,
               datos / "train.npz", datos / "static.npz")
    huellas = v18._huellas(fuentes)
    with np.load(datos / "static.npz", allow_pickle=False) as st:
        mapa = mapa_sinoptico(*(st[k] for k in ("gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons")))
    g, terreno, t, x, h, y, bloques = cargar_bloques_hasta_v13(datos, *v18.CACHES[:2], False)
    dispositivo = v18._mps()
    cache = destino / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    resultados = {}
    costos = {}
    for bloque in bloques:
        corte = bloque["corte"]
        if corte not in v18.CORTES or not bloque["evaluar"]:
            continue
        n_ent = int(np.searchsorted(t, corte))
        entrada = g, terreno, x, h, y[:n_ent], t
        predicciones = []
        for semilla in v18.semillas_rama("u4", corte):
            ruta = cache / f"{corte}-u4-geo-{semilla}.npz"
            firma = json.dumps([huellas, str(torch.__version__), corte, semilla, "MPS"], sort_keys=True)
            # Aislar el prototipo en este proceso. El entrenador original conserva
            # su código y las huellas de referencia de V18.
            with patch.object(v13, "UNetV13SatViento", partial(U4Geografica, mapa=mapa)):
                pred, costo = v18._cache_causal(
                    ruta, v13.entrenar_u4_sat_viento, entrada, bloque["idx"], corte,
                    semilla, dispositivo, firma,
                )
            if costo["n_ent"] != n_ent:
                raise ValueError(f"Número inesperado de horas de ajuste en {ruta}")
            predicciones.append(pred)
            costos[ruta.stem] = dict(costo, sha256=v18.v17.sha256(ruta), ultima_hora_entrenada=str(t[n_ent - 1]))
            v18._guardar_json(destino / "avance.json", {"entrenamientos": costos, "fuentes_sha256": huellas})
        resultados[corte] = v18.media_semillas(predicciones[0], predicciones[1:])
        print(f"{corte}: tres semillas U4 geográficas listas", flush=True)
    reporte = diagnosticar(datos, base, destino / "comparacion.json", u4_geo=resultados)
    estado = {
        "piloto": pasa_piloto(reporte["detalle"]),
        "tramos_medidos": len(reporte["detalle"]),
        "epsilon": v18.DELTA_MINIMO,
        "regresion_relativa_maxima": v18.REGRESION_MAXIMA,
        "holdout_independiente_medido": False,
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v18.ROOT, text=True).strip(),
        "segundos": round(perf_counter() - inicio, 2),
    }
    v18._guardar_json(destino / "resultados_u4_geografica.json", reporte | {"resumen": estado})
    print(f"Piloto U4 geográfica: {estado}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--destino", type=Path, default=DESTINO)
    parser.add_argument("--datos", type=Path, default=v18.ROOT / "data")
    args = parser.parse_args()
    args.destino.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with (args.destino / ".ejecucion.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (args.base / ".ejecucion.lock").open("a") as espera:
            print("Esperando el cierre de la referencia V18 antes de usar MPS.", flush=True)
            fcntl.flock(espera, fcntl.LOCK_SH)
            ejecutar(args.datos.resolve(), args.base, args.destino)
