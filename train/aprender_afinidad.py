"""Entrena Cordillera v9 con vectores GFS supervisados por WRF."""
import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np

from app.modelo import ROOT, ventanas
from app.modelo_hibrido import ModeloHibrido, afinidad, distancia_normalizada, distancia_sector, interpolar_gfs
from train.anclar import VENTANAS_VALIDACION, dias_antes, entrenar as entrenar_v8, preparar_validacion
from train.calibrar_residuos import CORTES, cargar
from train.entrenar import exportar_csv
from train.mejorar import metricas
from train.sectorizar import FIN_OFICIAL

FRACCION_SUPERVISADA = np.float32(.7)
PESO_ESPECIALISTA = np.float32(.15)
RANGO_SALIDA = 160


def aprender_metrica(z, respuesta, dias):
    pesos = np.exp(dias / 50).clip(.18)
    media = (z * pesos[:, None]).sum(0) / pesos.sum()
    desv = np.sqrt((pesos[:, None] * (z - media) ** 2).sum(0) / pesos.sum()).clip(.05)
    escala = np.sqrt(desv)
    centrado = (z - media) / escala
    matriz = centrado.T * pesos
    normal = matriz @ centrado
    normal.flat[::len(normal) + 1] += np.float32(.7) * np.trace(normal) / len(normal)
    centro_y = (respuesta * pesos[:, None]).sum(0) / pesos.sum()
    proyeccion = np.linalg.solve(normal, matriz @ (respuesta - centro_y))
    return media, escala, proyeccion, centrado @ proyeccion


def base_espacial(objetivo):
    rng = np.random.default_rng(811)
    muestra = rng.standard_normal((objetivo.shape[1], RANGO_SALIDA + 32), dtype=np.float32)
    q, _ = np.linalg.qr(objetivo @ muestra)
    bloque = q.T @ objetivo
    autovalores, ejes = np.linalg.eigh(bloque @ bloque.T)
    return (ejes[:, -RANGO_SALIDA:].T @ bloque) / np.sqrt(autovalores[-RANGO_SALIDA:, None].clip(1.e-8))


def ajustar_especialista(g, x, h, y, ent, dias, e):
    z = e["reg_referencias"]
    escala_salida = e["reg_esc_error"]
    base_wrf = e["reg_base"].reshape(len(e["reg_base"]), g.dem.size, 4)
    gfs = interpolar_gfs(g, x[ent]) - e["ancla_clima_gfs"][h[ent]]
    desajuste = y[ent] - gfs
    clima = np.stack([desajuste[(h[ent] == hora) & (dias >= -32)].mean(0) for hora in range(24)])
    objetivo = (desajuste - clima[h[ent]]) / escala_salida
    dist_global = distancia_normalizada(z, z, e["reg_normas"], e["reg_escala_dist"])
    horas = e["reg_horas_ref"]
    reg_temporal = .015 / np.exp(dias / 31).clip(.12)
    medias, escalas, proyecciones, vectores, distancias, bases, coeficientes = [], [], [], [], [], [], []
    for j, canales in enumerate((slice(0, 2), slice(2, 4))):
        wrf = (y[ent][..., canales] - e["reg_clima"][h[ent]][..., canales]) / escala_salida[canales]
        respuesta = wrf.reshape(len(ent), -1) @ base_wrf[..., canales].reshape(len(base_wrf), -1).T
        media, escala, proyeccion, memoria = aprender_metrica(z, respuesta, dias)
        d = distancia_normalizada(memoria, memoria, np.sum(memoria ** 2, axis=1), 1)
        normalizacion = np.median(d).clip(.001)
        d /= normalizacion
        campos = objetivo[..., canales].reshape(len(ent), -1)
        base = base_espacial(campos)
        reducido = campos @ base.T
        coefs = []
        for i, proy in enumerate(e["zona_proyecciones"][:, j]):
            local = z @ proy
            dist = distancia_normalizada(local, local, np.sum(local ** 2, axis=1), e["zona_escalas"][i, j])
            dist = distancia_sector(dist_global, dist, True)
            kernel = afinidad((1 - FRACCION_SUPERVISADA) * dist + FRACCION_SUPERVISADA * d, horas[:, None], horas)
            kernel.flat[::len(kernel) + 1] += reg_temporal
            coefs.append(np.linalg.solve(kernel, reducido))
        medias.append(media)
        escalas.append(escala)
        proyecciones.append(proyeccion)
        vectores.append(memoria)
        distancias.append(normalizacion)
        bases.append(base)
        coeficientes.append(np.stack(coefs))
    print(f"Afinidad supervisada ajustada con {len(ent)} horas oficiales y dos grupos de variables.", flush=True)
    return {
        "sup_media": np.stack(medias), "sup_escala": np.stack(escalas),
        "sup_proyeccion": np.stack(proyecciones), "sup_vectores": np.stack(vectores),
        "sup_distancia": np.array(distancias), "sup_base": np.stack(bases),
        "sup_coeficientes": np.stack(coeficientes, axis=1), "sup_clima": clima,
        "sup_fraccion": FRACCION_SUPERVISADA, "sup_peso": PESO_ESPECIALISTA,
    }


def validar(datos, corte):
    g, t, x, h, y, ent, dias, clima, v7, ancla = preparar_validacion(datos, corte)
    v8 = v7 | ancla
    v9 = v8 | ajustar_especialista(g, x, h, y, ent, dias, v8)
    fin = CORTES[CORTES.index(corte) + 1]
    val = np.flatnonzero((t >= corte) & (t < fin))
    fase = h[val] % 3 == 0
    control = fase & (t[val] >= f"{corte[:6]}2300")
    for nombre, estado in (("v8", v8), ("v9", v9)):
        pred = ModeloHibrido(g, estado, "numpy").predecir(x[val], t[val])
        for tramo, sel in (("horario Kaggle", fase), ("desde el día 23", control), ("todas las horas", slice(None))):
            if isinstance(sel, np.ndarray) and not sel.any():
                continue
            score, rmse = metricas(pred[sel], y[val][sel], clima[h[val][sel]])
            print(f"{corte} | {tramo} | {nombre} | skill {score:.6f} | RMSE {rmse}", flush=True)


def entrenar(datos, destino):
    with tempfile.TemporaryDirectory() as temp:
        entrenar_v8(datos, Path(temp))
        with np.load(Path(temp) / "cordillera_v8.npz", allow_pickle=False) as archivo:
            base = dict(archivo)
    g, _, _, t, _, x, h, y = cargar(datos)
    ent = np.flatnonzero(t < FIN_OFICIAL)
    base.update(ajustar_especialista(g, x, h, y, ent, dias_antes(t[ent], FIN_OFICIAL), base))
    with np.load(datos / "test.npz", allow_pickle=False) as archivo:
        tiempos = archivo["times"]
        if min(tiempos) <= max(t):
            raise ValueError("Se solapan entrenamiento y prueba.")
        x_test = ventanas(archivo["X"], tiempos)
    pred = ModeloHibrido(g, base, "numpy").predecir(x_test, tiempos)
    destino.mkdir(parents=True, exist_ok=True)
    pesos, csv = destino / "cordillera_v9.npz", destino / "submission_v9.csv"
    np.savez_compressed(pesos, **base)
    exportar_csv(datos, csv, pred, tiempos, g.forma)
    for ruta in (pesos, csv):
        print(f"{ruta.name} | {ruta.stat().st_size:,} bytes | SHA-256 {hashlib.sha256(ruta.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=ROOT / "data")
    parser.add_argument("--destino", type=Path, default=ROOT / "salidas" / "candidato_v9")
    parser.add_argument("--validar", choices=VENTANAS_VALIDACION + ("2024040100",),
                        help="compara v8 y v9 antes del ajuste final")
    args = parser.parse_args()
    if args.validar:
        validar(args.datos, args.validar)
    else:
        entrenar(args.datos, args.destino)
