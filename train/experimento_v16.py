"""Calibra el viento este-oeste con residuos causales del ensamble V14."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from app.modelo import ROOT
from train.afinar_viento import CORTE_ADICIONAL
from train.entrenar import exportar_csv
from train.entrenar_v13 import verificar_csv
from train.entrenar_v15 import inferir_v14, sha256, verificar_paridad_csv_v14
from train.estructuras_aprendizaje import HistorialEnlazado
from train.experimento_v14 import cargar_bloques_hasta_v13
from train.experimento_v15 import aprobado, evaluar_tramos, prediccion_v14, validar_pesos_v14

CANAL_U = 2
ESCALA = np.float32(2.)
PENALIZACION = np.float32(.05)
APORTE = np.float32(.12)
VELOCIDAD_PLENA = np.float32(5.)
CORTE_PRINCIPAL = "2024061600"


def rasgos_u(h, base_u, clima_u, deltas_u):
    angulo = h.astype(np.float32) * np.float32(np.pi / 12)
    constante = np.ones_like(base_u)
    locales = (constante, constante * np.sin(angulo[:, None]), constante * np.cos(angulo[:, None]),
               (base_u - clima_u) / ESCALA)
    return np.concatenate((np.stack(locales, axis=-1), deltas_u / ESCALA), axis=-1)


def resumir(rasgos, error_u):
    x = rasgos.transpose(1, 2, 0).copy()
    y = (error_u.T.astype(x.dtype, copy=False) / ESCALA)[..., None]
    return x @ x.swapaxes(-1, -2), (x @ y)[..., 0], len(rasgos)


def ajustar(historial):
    gram, objetivo, n = (sum(columna) for columna in zip(*historial))
    diagonal = np.eye(gram.shape[-1], dtype=np.float32) * PENALIZACION
    return torch.linalg.solve(torch.from_numpy(gram / n + diagonal),
                              torch.from_numpy((objetivo / n)[..., None])).numpy()[..., 0]


def aplicar(base, rasgos, coeficientes):
    pred = base.copy()
    u = base[..., CANAL_U]
    residuo = np.einsum("tpf,pf->tp", rasgos, coeficientes) * ESCALA
    confianza = (np.abs(u) / VELOCIDAD_PLENA).clip(.15, 1.)
    pred[..., CANAL_U] += APORTE * residuo * confianza
    return pred


def evaluar(datos, caches, base_v14, destino):
    destino.mkdir(parents=True, exist_ok=True)
    ruta = destino / "resultados_v16.json"
    estado = destino / "estado_v16.npz"
    if ruta.exists() or estado.exists():
        raise FileExistsError(f"El destino ya contiene resultados V16: {destino}")
    with np.load(base_v14, allow_pickle=False) as f:
        validar_pesos_v14(f)

    torch.set_num_threads(4)
    _, _, tiempos, _, h, y, bloques = cargar_bloques_hasta_v13(datos, *caches[:2], True)
    historial = HistorialEnlazado()
    parcial = None
    filas = []
    for bloque in bloques:
        if not bloque["evaluar"]:
            continue
        corte = bloque["corte"]
        ids = bloque["idx"]
        base, diferencias = prediccion_v14(bloque, caches[2])
        rasgos = rasgos_u(h[ids], base[..., CANAL_U], bloque["clima"][..., CANAL_U],
                           diferencias[..., CANAL_U, :])
        registros = historial.snapshot()
        if bloque["adicional"]:
            if parcial is None:
                raise ValueError("Falta el historial anterior al corte adicional de V16.")
            registros = (*registros[:-1], parcial)
        pred = aplicar(base, rasgos, ajustar(registros)) if registros else base
        mediciones = evaluar_tramos(bloque, base, pred)
        for fila in mediciones:
            fila["v16"] = fila.pop("v15")
            fila["rmse_v16"] = fila.pop("rmse_v15")
            fila["extremos_v16"] = fila.pop("extremos_v15")
        filas.extend(mediciones)
        print(f"{corte} | " + " | ".join(f"{f['tramo']}: {f['delta']:+.8f}" for f in mediciones), flush=True)
        if not bloque["adicional"]:
            error_u = bloque["y"][..., CANAL_U] - base[..., CANAL_U]
            historial.append(resumir(rasgos, error_u))
            if corte == CORTE_PRINCIPAL:
                previo = tiempos[ids] < CORTE_ADICIONAL
                parcial = resumir(rasgos[previo], error_u[previo])

    digest = sha256(base_v14)
    aceptado = aprobado(filas)
    resumen = dict(aceptado=aceptado, tramos=len(filas), ganados=sum(f["delta"] > 0 for f in filas),
                   delta_minimo=min(f["delta"] for f in filas), delta_medio=float(np.mean([f["delta"] for f in filas])))
    ruta.write_text(json.dumps(dict(base_v14_sha256=digest, resumen=resumen, detalle=filas), indent=2,
                               allow_nan=False), encoding="utf-8")
    if aceptado:
        clima_u = np.stack([y[h == hora, :, CANAL_U].mean(0) for hora in range(24)])
        np.savez_compressed(estado, coeficientes=ajustar(historial), clima_u=clima_u, base_v14_sha256=digest)
    print(resumen, flush=True)


def exportar(datos, base_v11, base_v14, experimento, destino):
    informe = json.loads((experimento / "resultados_v16.json").read_text(encoding="utf-8"))
    digest = sha256(base_v14)
    if (informe["resumen"]["aceptado"] is not True or not aprobado(informe["detalle"])
            or informe["base_v14_sha256"] != digest):
        raise ValueError("V16 requiere un backtest aprobado contra el mismo V14.")
    estado = experimento / "estado_v16.npz"
    with np.load(estado, allow_pickle=False) as f:
        coeficientes, clima = f["coeficientes"], f["clima_u"]
        if str(f["base_v14_sha256"].item()) != digest:
            raise ValueError("La corrección V16 pertenece a otro checkpoint V14.")
    destino.mkdir(parents=True, exist_ok=True)
    nombres = ("submission_v16.csv", "verificacion_v16.json")
    if any((destino / nombre).exists() for nombre in nombres):
        raise FileExistsError(f"El destino ya contiene artefactos V16: {destino}")

    inicio = perf_counter()
    g, _, h, t, base, deltas = inferir_v14(datos, base_v11, base_v14)
    tiempo_base = perf_counter() - inicio
    verificar_paridad_csv_v14(datos, base_v14.parent / "submission_v14.csv", base, t, g.forma)
    if coeficientes.shape != (g.dem.size, 9) or clima.shape != (24, g.dem.size):
        raise ValueError("Las formas de la corrección V16 no coinciden con la grilla.")
    inicio = perf_counter()
    # Las ventanas completas ya están calculadas por V14. Ajusta U en lotes pequeños.
    pred = base.copy()
    for i in range(0, len(h), 24):
        lote = slice(i, i + 24)
        rasgos = rasgos_u(h[lote], base[lote, :, CANAL_U], clima[h[lote]], deltas[lote, :, CANAL_U])
        pred[lote] = aplicar(base[lote], rasgos, coeficientes)
    tiempo_correccion = perf_counter() - inicio

    with TemporaryDirectory(prefix=".v16-", dir=destino) as tmp:
        csv, verificacion = (Path(tmp) / nombre for nombre in nombres)
        exportar_csv(datos, csv, pred, t, g.forma)
        valores = dict(verificar_csv(datos, csv), base_v14_sha256=digest, estado_v16_sha256=sha256(estado),
                       submission_v16_sha256=sha256(csv), horas_test=len(h),
                       inferencia_v14_s=tiempo_base, correccion_v16_s=tiempo_correccion)
        verificacion.write_text(json.dumps(valores, indent=2), encoding="utf-8")
        for archivo in (csv, verificacion):
            archivo.replace(destino / archivo.name)
    print(f"{destino / nombres[0]} | SHA-256 {valores['submission_v16_sha256']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    salida = ROOT / "salidas"
    parser.add_argument("--datos", type=Path, default=ROOT / "data")
    parser.add_argument("--experimento", type=Path, default=salida / "experimentos_v16_mps")
    parser.add_argument("--base-v14", type=Path, default=salida / "candidato_v14_mps" / "cordillera_v14.npz")
    parser.add_argument("--destino", type=Path, default=salida / "candidato_v16_mps")
    parser.add_argument("--exportar", action="store_true")
    args = parser.parse_args()
    if args.exportar:
        exportar(args.datos, ROOT / "models" / "cordillera_v11.npz", args.base_v14, args.experimento, args.destino)
    else:
        caches = tuple(salida / f"experimentos_v{v}_mps" / "cache" for v in (12, 13, 14))
        evaluar(args.datos, caches, args.base_v14, args.experimento)
