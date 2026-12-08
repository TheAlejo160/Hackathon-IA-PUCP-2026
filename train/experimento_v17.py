"""Evalúa una corrección causal horaria y exporta V17 solo si gana los 12 tramos."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from app.calibracion import describir_relieve
from app.modelo import ROOT
from app.modelo_hibrido import ModeloHibrido
from train.calibrar_residuos import CORTES
from train.entrenar import exportar_csv
from train.entrenar_v13 import verificar_csv
from train.entrenar_v14 import predecir_u5_numpy
from train.entrenar_v15 import inferir_v14, verificar_paridad_csv_v14
from train.experimento_v14 import cargar_bloques_hasta_v13
from train.experimento_v15 import evaluar_tramos, prediccion_v14, validar_pesos_v14
from train.experimento_v13 import interpolar_paso
from train.probar_moe import VENTANAS

SEMILLA_RFF = 77
PUNTOS_RFF = 100
COMPONENTES_RFF = 384
ESCALAS = np.array([10.0, 1.0, 2.0, 2.0], dtype=np.float32)
ALPHA_RFF = np.array([0.40, 0.40, 0.15, 0.15], dtype=np.float32)
PESO_H0_RIDGE = 0.6
PESO_H0 = np.array([0.50, 0.70, 0.85, 0.85], dtype=np.float32)
PESO_U5_H0 = np.array([0.50, 0.30, 0.15, 0.15], dtype=np.float32)
VERSION_ESTADO = 1


def sha256(ruta):
    digest = hashlib.sha256()
    with Path(ruta).open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def interpolar_alrededor(grilla, paso):
    actual = paso.reshape(len(paso), -1, 4)
    return [
        sum(actual[:, indices] * peso[:, None]
            for indices, peso in zip(direccion, grilla.coeficientes))
        for direccion in grilla.alrededor
    ]


def preparar_gfs(grilla, x):
    gfs = interpolar_paso(grilla, x[:, 2])
    alrededor = interpolar_alrededor(grilla, x[:, 2])
    return gfs, alrededor[1] - alrededor[0], alrededor[3] - alrededor[2]


def caracteristicas_h0(gfs, grad_ns, grad_ew, media=None, desviacion=None):
    tc = gfs[..., 1] - np.float32(273.15)
    gamma = np.log(np.clip(gfs[..., 0] / 100.0, 0.02, 1.0)) + 17.67 * tc / (tc + 243.5)
    td = 243.5 * gamma / np.maximum(17.67 - gamma, 1.0)
    raw = np.concatenate((gfs, grad_ns, grad_ew, (tc - td)[..., None]), axis=-1)
    if media is None:
        media = raw.mean(0, keepdims=True)
        desviacion = raw.std(0, keepdims=True).clip(1e-2)
    normal = np.clip((raw - media) / desviacion, -6.0, 6.0)
    sinoptico = np.broadcast_to(
        normal[..., :4].mean(1, keepdims=True), (*normal.shape[:2], 4)
    )
    rasgos = np.concatenate(
        (np.ones((*normal.shape[:2], 1), dtype=np.float32), normal, sinoptico), axis=-1
    )
    return rasgos.astype(np.float32), media.astype(np.float32), desviacion.astype(np.float32)


def ajustar_h0(indices, h, y, gfs, grad_ns, grad_ew):
    entrenamiento = indices[(h[indices] == 0)]
    if not len(entrenamiento):
        raise ValueError("No hay horas 00 UTC anteriores para ajustar el corrector H0.")
    rasgos, media, desviacion = caracteristicas_h0(
        gfs[entrenamiento], grad_ns[entrenamiento], grad_ew[entrenamiento]
    )
    objetivo = y[entrenamiento] - gfs[entrenamiento]
    xt = rasgos.transpose(1, 2, 0)
    yt = objetivo.transpose(1, 0, 2)
    penalizacion = np.eye(rasgos.shape[-1], dtype=np.float32) * PESO_H0_RIDGE
    penalizacion[0, 0] = 1e-4
    gram = xt @ xt.swapaxes(1, 2) / len(entrenamiento) + penalizacion
    rhs = xt @ yt / len(entrenamiento)
    coeficientes = np.linalg.solve(gram, rhs)
    return media, desviacion, coeficientes.astype(np.float32)


def predecir_h0(indices, gfs, grad_ns, grad_ew, modelo):
    media, desviacion, coeficientes = modelo
    rasgos, _, _ = caracteristicas_h0(
        gfs[indices], grad_ns[indices], grad_ew[indices], media, desviacion
    )
    pred = gfs[indices] + np.einsum("tpf,pfv->tpv", rasgos, coeficientes)
    pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
    return pred


def caracteristicas_rff(indices, horas, terreno, gfs, grad_ns, grad_ew, tendencia,
                        v10, expertos, puntos=None):
    base = v10[indices]
    ramas = expertos[indices]
    gl = gfs[indices]
    tc = gl[..., 1] - np.float32(273.15)
    gamma = np.log(np.clip(gl[..., 0] / 100.0, 0.02, 1.0)) + 17.67 * tc / (tc + 243.5)
    td = 243.5 * gamma / np.maximum(17.67 - gamma, 1.0)
    deficit = (tc - td)[..., None]
    upslope = (
        gl[..., 2] * terreno[None, :, 2]
        + gl[..., 3] * terreno[None, :, 1]
    )[..., None]
    adv_rh = (
        -(gl[..., 2] * grad_ew[indices, :, 0] + gl[..., 3] * grad_ns[indices, :, 0])
    )[..., None]
    adv_t = (
        -(gl[..., 2] * grad_ew[indices, :, 1] + gl[..., 3] * grad_ns[indices, :, 1])
    )[..., None]
    sinoptico = np.broadcast_to(gl.mean(1, keepdims=True), gl.shape)
    angulo = horas[indices].astype(np.float32) * np.float32(np.pi / 12.0)
    ciclo = np.broadcast_to(
        np.stack((np.sin(angulo), np.cos(angulo), np.sin(2 * angulo), np.cos(2 * angulo)), -1)[
            :, None, :
        ],
        (*gl.shape[:2], 4),
    )
    relieve = np.broadcast_to(terreno[None, :, :], (*gl.shape[:2], terreno.shape[1]))
    raw = np.concatenate(
        (
            base,
            ramas[..., 0] - base,
            ramas[..., 1] - base,
            ramas[..., 2] - base,
            gl,
            grad_ns[indices],
            grad_ew[indices],
            tendencia[indices],
            sinoptico,
            deficit,
            upslope,
            adv_rh,
            adv_t,
            ciclo,
            relieve,
        ),
        axis=-1,
    )
    return raw if puntos is None else raw[:, puntos]


def _rff(muestras, proyeccion):
    activacion = muestras @ proyeccion
    return np.concatenate(
        (np.ones((len(muestras), 1), dtype=np.float32), muestras * 0.35,
         np.cos(activacion), np.sin(activacion)),
        axis=1,
    )


def ajustar_rff(indices, horas, y, terreno, gfs, grad_ns, grad_ew, tendencia,
                v10, expertos):
    if not len(indices):
        raise ValueError("No hay predicciones V10 causales para ajustar el corrector RFF.")
    rng = np.random.default_rng(SEMILLA_RFF)
    puntos = rng.choice(v10.shape[1], PUNTOS_RFF, replace=False)
    suma = suma2 = None
    cantidad = 0
    for inicio in range(0, len(indices), 24):
        lote = indices[inicio:inicio + 24]
        raw = caracteristicas_rff(
            lote, horas, terreno, gfs, grad_ns, grad_ew, tendencia, v10, expertos
        )
        if suma is None:
            suma = np.zeros(raw.shape[-1], dtype=np.float64)
            suma2 = np.zeros(raw.shape[-1], dtype=np.float64)
        suma += raw.sum(axis=(0, 1), dtype=np.float64)
        suma2 += np.square(raw.astype(np.float64)).sum(axis=(0, 1), dtype=np.float64)
        cantidad += raw.shape[0] * raw.shape[1]
    media = (suma / cantidad).astype(np.float32)
    desviacion = np.sqrt(np.maximum(suma2 / cantidad - media.astype(np.float64) ** 2, 1e-8))
    desviacion = desviacion.astype(np.float32).clip(1e-3)

    z_partes = []
    for inicio in range(0, len(indices), 24):
        lote = indices[inicio:inicio + 24]
        raw = caracteristicas_rff(
            lote, horas, terreno, gfs, grad_ns, grad_ew, tendencia, v10, expertos, puntos
        )
        z_partes.append(np.clip((raw - media) / desviacion, -6.0, 6.0).reshape(-1, len(media)))
    z = np.concatenate(z_partes, axis=0).astype(np.float32)
    objetivo = (
        (y[indices][:, puntos] - v10[indices][:, puntos]) / ESCALAS
    ).reshape(-1, 4).astype(np.float32)
    proyeccion = rng.standard_normal(
        (z.shape[1], COMPONENTES_RFF), dtype=np.float32
    ) * np.float32(0.20 / np.sqrt(z.shape[1]))
    phi = _rff(z, proyeccion)
    gram = phi.T @ phi
    gram.flat[::len(gram) + 1] += np.float32(0.05 * len(phi))
    coeficientes = np.linalg.solve(gram, phi.T @ objetivo).astype(np.float32)
    return media, desviacion, proyeccion, coeficientes


def predecir_rff(indices, horas, terreno, gfs, grad_ns, grad_ew, tendencia,
                 v10, expertos, modelo):
    media, desviacion, proyeccion, coeficientes = modelo
    salida = np.empty((len(indices), v10.shape[1], 4), dtype=np.float32)
    for inicio in range(0, len(indices), 6):
        lote = indices[inicio:inicio + 6]
        raw = caracteristicas_rff(
            lote, horas, terreno, gfs, grad_ns, grad_ew, tendencia, v10, expertos
        )
        z = np.clip((raw - media) / desviacion, -6.0, 6.0).reshape(-1, len(media))
        salida[inicio:inicio + len(lote)] = (
            _rff(z, proyeccion) @ coeficientes
        ).reshape(len(lote), v10.shape[1], 4) * ESCALAS
    return salida


def cargar_predicciones_v10(t, y, cache_v12):
    v10 = np.full_like(y, np.nan, dtype=np.float32)
    expertos = np.full((*y.shape, 3), np.nan, dtype=np.float32)
    presentes = np.zeros(len(t), dtype=bool)
    for corte in VENTANAS:
        if corte not in CORTES:
            continue
        fin = CORTES[CORTES.index(corte) + 1]
        indices = np.flatnonzero((t >= corte) & (t < fin))
        ruta = cache_v12 / f"mapas-{corte}.npz"
        with np.load(ruta, allow_pickle=False) as archivo:
            mapas, ramas = archivo["v10"], archivo["expertos"]
        if len(indices) != len(mapas) or ramas.shape != (*mapas.shape, 3):
            raise ValueError(f"La caché V10 no coincide con el bloque {corte}.")
        v10[indices] = mapas
        expertos[indices] = ramas
        presentes[indices] = True
    if not presentes.any():
        raise FileNotFoundError(f"No hay cachés causales de V10 en {cache_v12}.")
    return v10, expertos, presentes


def _guardar_estado(ruta, h0, rff, digest_v14, digest_v10, horas_rff):
    np.savez_compressed(
        ruta,
        version=np.int32(VERSION_ESTADO),
        h0_media=h0[0],
        h0_desviacion=h0[1],
        h0_coeficientes=h0[2],
        rff_media=rff[0],
        rff_desviacion=rff[1],
        rff_proyeccion=rff[2],
        rff_coeficientes=rff[3],
        base_v14_sha256=np.array(digest_v14),
        base_v10_sha256=np.array(digest_v10),
        horas_rff=np.int32(horas_rff),
        semilla=np.int32(SEMILLA_RFF),
        alpha_rff=ALPHA_RFF,
        peso_h0=PESO_H0,
        peso_u5_h0=PESO_U5_H0,
    )


def _cargar_estado(ruta, digest_v14, digest_v10):
    with np.load(ruta, allow_pickle=False) as archivo:
        if int(archivo["version"]) != VERSION_ESTADO:
            raise ValueError("La versión del estado V17 no es compatible.")
        if (str(archivo["base_v14_sha256"].item()) != digest_v14
                or str(archivo["base_v10_sha256"].item()) != digest_v10):
            raise ValueError("El estado V17 pertenece a otros checkpoints base.")
        if (not np.array_equal(archivo["alpha_rff"], ALPHA_RFF)
                or not np.array_equal(archivo["peso_h0"], PESO_H0)
                or not np.array_equal(archivo["peso_u5_h0"], PESO_U5_H0)):
            raise ValueError("La mezcla V17 del estado no coincide con el código.")
        h0 = (archivo["h0_media"], archivo["h0_desviacion"], archivo["h0_coeficientes"])
        rff = (
            archivo["rff_media"], archivo["rff_desviacion"],
            archivo["rff_proyeccion"], archivo["rff_coeficientes"],
        )
    return h0, rff


def evaluar(datos, cache_v12, cache_v13, cache_v14, base_v14, base_v10, destino):
    destino.mkdir(parents=True, exist_ok=True)
    informe = destino / "resultados_v17.json"
    estado = destino / "estado_v17.npz"
    if informe.exists() or estado.exists():
        raise FileExistsError(f"El destino ya contiene resultados V17: {destino}")

    with np.load(base_v14, allow_pickle=False) as archivo:
        validar_pesos_v14(archivo)
    g, terreno, t, x, h, y, bloques = cargar_bloques_hasta_v13(
        datos, cache_v12, cache_v13, True
    )
    gfs, grad_ns, grad_ew = preparar_gfs(g, x)
    tendencia = gfs - interpolar_paso(g, x[:, 0])
    v10, expertos, presentes = cargar_predicciones_v10(t, y, cache_v12)
    digest_v14, digest_v10 = sha256(base_v14), sha256(base_v10)
    filas = []

    for bloque in bloques:
        if not bloque["evaluar"]:
            continue
        corte, indices = bloque["corte"], bloque["idx"]
        pred14, deltas = prediccion_v14(bloque, cache_v14)
        sufijo = f"{corte}-adicional" if bloque["adicional"] else corte
        with np.load(cache_v14 / f"unet-U5_geo-{sufijo}.npz", allow_pickle=False) as archivo:
            u5 = archivo["pred"]

        entrenamiento_h0 = np.flatnonzero((t < corte) & (h == 0))
        modelo_h0 = ajustar_h0(entrenamiento_h0, h, y, gfs, grad_ns, grad_ew)
        horas_cero = bloque["horas"] == 0
        h0 = predecir_h0(
            indices[horas_cero], gfs, grad_ns, grad_ew, modelo_h0
        )

        entrenamiento_rff = np.flatnonzero(presentes & (t < corte) & (h > 0))
        modelo_rff = ajustar_rff(
            entrenamiento_rff, h, y, terreno, gfs, grad_ns, grad_ew, tendencia,
            v10, expertos,
        )
        horas_restantes = ~horas_cero
        residual = predecir_rff(
            indices[horas_restantes], h, terreno, gfs, grad_ns, grad_ew,
            tendencia, v10, expertos, modelo_rff,
        )
        pred = pred14.copy()
        if horas_cero.any():
            pred[horas_cero] = (
                PESO_H0[None, None, :] * h0
                + PESO_U5_H0[None, None, :] * u5[horas_cero]
            )
        if horas_restantes.any():
            pred[horas_restantes] += ALPHA_RFF * np.clip(
                residual, -1.5 * ESCALAS, 1.5 * ESCALAS
            )
        pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
        nuevas = evaluar_tramos(bloque, pred14, pred)
        for fila in nuevas:
            fila["v17"] = fila.pop("v15")
            fila["rmse_v17"] = fila.pop("rmse_v15")
            fila["extremos_v17"] = fila.pop("extremos_v15")
        filas.extend(nuevas)
        print(
            f"{corte} | "
            + " | ".join(f"{fila['tramo']}: {fila['delta']:+.8f}" for fila in nuevas),
            flush=True,
        )

    aceptado = len(filas) == 12 and all(
        np.isfinite(fila["delta"]) and fila["delta"] > 0 for fila in filas
    )
    resumen = {
        "aceptado": aceptado,
        "tramos": len(filas),
        "ganados": sum(fila["delta"] > 0 for fila in filas),
        "delta_minimo": min((fila["delta"] for fila in filas), default=None),
        "delta_medio": float(np.mean([fila["delta"] for fila in filas])) if filas else None,
    }
    resultado = {
        "base_v14_sha256": digest_v14,
        "base_v10_sha256": digest_v10,
        "causal": True,
        "metodo": "Ridge espacial en H0 + RFF residual V10 causal para H>0",
        "configuracion": {
            "componentes_rff": COMPONENTES_RFF,
            "puntos_rff": PUNTOS_RFF,
            "alpha_rff": ALPHA_RFF.tolist(),
            "peso_h0": PESO_H0.tolist(),
            "peso_u5_h0": PESO_U5_H0.tolist(),
        },
        "resumen": resumen,
        "detalle": filas,
    }
    if aceptado:
        entrenamiento_h0 = np.flatnonzero(h == 0)
        h0_final = ajustar_h0(entrenamiento_h0, h, y, gfs, grad_ns, grad_ew)
        entrenamiento_rff = np.flatnonzero(presentes & (h > 0))
        rff_final = ajustar_rff(
            entrenamiento_rff, h, y, terreno, gfs, grad_ns, grad_ew, tendencia,
            v10, expertos,
        )
        _guardar_estado(
            estado, h0_final, rff_final, digest_v14, digest_v10, len(entrenamiento_rff)
        )
        resultado["estado_v17_sha256"] = sha256(estado)
    informe.write_text(json.dumps(resultado, indent=2, allow_nan=False), encoding="utf-8")
    print(f"V17 {'aprobado' if aceptado else 'descartado'}: {resumen}", flush=True)


def _predecir_expertos_v10(grilla, estado_v10, x, h, tiempos):
    estado_v8 = {
        clave: valor for clave, valor in estado_v10.items()
        if not clave.startswith(("sup_", "hora_"))
    }
    estado_v9 = {
        clave: valor for clave, valor in estado_v10.items()
        if not clave.startswith("hora_")
    }
    pred_v8 = ModeloHibrido(grilla, estado_v8, "numpy").predecir(x, tiempos)
    pred_v9 = ModeloHibrido(grilla, estado_v9, "numpy").predecir(x, tiempos)
    modelo_v10 = ModeloHibrido(grilla, estado_v10, "numpy")
    pred_v10 = modelo_v10.predecir(x, tiempos)
    horario = []
    for inicio in range(0, len(h), 24):
        _, _, _, campo = modelo_v10.predecir_campos_regionales(
            x[inicio:inicio + 24], h[inicio:inicio + 24]
        )
        if campo is None:
            raise ValueError("El checkpoint V10 no contiene el experto horario.")
        campo[..., (0, 2)] = pred_v10[inicio:inicio + 24, :, (0, 2)]
        horario.append(campo)
    return pred_v10, np.stack((pred_v8, pred_v9, np.concatenate(horario)), axis=-1)


def exportar(datos, base_v11, base_v14, base_v10, experimento, destino):
    informe = json.loads((experimento / "resultados_v17.json").read_text(encoding="utf-8"))
    digest_v14, digest_v10 = sha256(base_v14), sha256(base_v10)
    detalle = informe.get("detalle", [])
    if (informe.get("resumen", {}).get("aceptado") is not True
            or len(detalle) != 12
            or any(not np.isfinite(fila["delta"]) or fila["delta"] <= 0 for fila in detalle)
            or informe.get("base_v14_sha256") != digest_v14
            or informe.get("base_v10_sha256") != digest_v10):
        raise ValueError("V17 exige ganar estrictamente los 12 tramos con los mismos checkpoints.")
    estado_ruta = experimento / "estado_v17.npz"
    if not estado_ruta.is_file() or sha256(estado_ruta) != informe.get("estado_v17_sha256"):
        raise ValueError("Falta el estado V17 aprobado o su hash no coincide.")
    h0, rff = _cargar_estado(estado_ruta, digest_v14, digest_v10)

    grilla, x, h, tiempos, base, _ = inferir_v14(datos, base_v11, base_v14)
    verificar_paridad_csv_v14(
        datos, base_v14.parent / "submission_v14.csv", base, tiempos, grilla.forma
    )
    with np.load(base_v14, allow_pickle=False) as archivo:
        estado_v14 = dict(archivo)
    u5 = predecir_u5_numpy(grilla, estado_v14, x, h)

    with np.load(base_v10, allow_pickle=False) as archivo:
        estado_v10 = dict(archivo)
    pred_v10, expertos = _predecir_expertos_v10(grilla, estado_v10, x, h, tiempos)
    gfs, grad_ns, grad_ew = preparar_gfs(grilla, x)
    tendencia = gfs - interpolar_paso(grilla, x[:, 0])
    terreno = describir_relieve(grilla)
    pred = base.copy()
    horas_cero = h == 0
    if horas_cero.any():
        h0_pred = predecir_h0(
            np.flatnonzero(horas_cero), gfs, grad_ns, grad_ew, h0
        )
        pred[horas_cero] = (
            PESO_H0[None, None, :] * h0_pred
            + PESO_U5_H0[None, None, :] * u5[horas_cero]
        )
    horas_restantes = ~horas_cero
    if horas_restantes.any():
        residual = predecir_rff(
            np.flatnonzero(horas_restantes), h, terreno, gfs, grad_ns,
            grad_ew, tendencia, pred_v10, expertos, rff,
        )
        pred[horas_restantes] += ALPHA_RFF * np.clip(
            residual, -1.5 * ESCALAS, 1.5 * ESCALAS
        )
    pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)

    destino.mkdir(parents=True, exist_ok=True)
    csv = destino / "submission_v17.csv"
    correccion = destino / "correccion_v17.npz"
    verificacion = destino / "verificacion_v17.json"
    if any(ruta.exists() for ruta in (csv, correccion, verificacion)):
        raise FileExistsError(f"El destino ya contiene artefactos V17: {destino}")
    with TemporaryDirectory(prefix=".v17-", dir=destino) as temporal:
        temporal = Path(temporal)
        csv_tmp = temporal / csv.name
        correccion_tmp = temporal / correccion.name
        verificacion_tmp = temporal / verificacion.name
        np.savez_compressed(
            correccion_tmp,
            **{clave: valor for clave, valor in zip(
                ("h0_media", "h0_desviacion", "h0_coeficientes",
                 "rff_media", "rff_desviacion", "rff_proyeccion", "rff_coeficientes"),
                (*h0, *rff),
            )},
            base_v14_sha256=np.array(digest_v14),
            base_v10_sha256=np.array(digest_v10),
            version=np.int32(VERSION_ESTADO),
            alpha_rff=ALPHA_RFF,
            peso_h0=PESO_H0,
            peso_u5_h0=PESO_U5_H0,
        )
        exportar_csv(datos, csv_tmp, pred, tiempos, grilla.forma)
        control = {
            "base_v14_sha256": digest_v14,
            "base_v10_sha256": digest_v10,
            "estado_v17_sha256": sha256(estado_ruta),
            "correccion_v17_sha256": sha256(correccion_tmp),
            "submission_v17_sha256": sha256(csv_tmp),
            "verificacion_csv": verificar_csv(datos, csv_tmp),
            "horas_test": len(tiempos),
        }
        verificacion_tmp.write_text(json.dumps(control, indent=2), encoding="utf-8")
        for origen, destino_final in (
            (correccion_tmp, correccion), (csv_tmp, csv), (verificacion_tmp, verificacion)
        ):
            origen.replace(destino_final)
    print(f"{csv} | SHA-256 {control['submission_v17_sha256']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    salidas = ROOT / "salidas"
    parser.add_argument("--datos", type=Path, default=ROOT / "data")
    parser.add_argument("--cache-v12", type=Path, default=salidas / "experimentos_v12_mps" / "cache")
    parser.add_argument("--cache-v13", type=Path, default=salidas / "experimentos_v13_mps" / "cache")
    parser.add_argument("--cache-v14", type=Path, default=salidas / "experimentos_v14_mps" / "cache")
    parser.add_argument("--base-v11", type=Path, default=ROOT / "models" / "cordillera_v11.npz")
    parser.add_argument("--base-v14", type=Path, default=salidas / "candidato_v14_mps" / "cordillera_v14.npz")
    parser.add_argument("--base-v10", type=Path, default=ROOT / "models" / "cordillera_v10.npz")
    parser.add_argument("--experimento", type=Path, default=salidas / "experimentos_v17_rff_mps")
    parser.add_argument("--destino", type=Path, default=salidas / "candidato_v17_mps")
    parser.add_argument("--exportar", action="store_true")
    args = parser.parse_args()
    if args.exportar:
        exportar(
            args.datos, args.base_v11, args.base_v14, args.base_v10,
            args.experimento, args.destino,
        )
    else:
        torch.set_num_threads(4)
        evaluar(
            args.datos, args.cache_v12, args.cache_v13, args.cache_v14,
            args.base_v14, args.base_v10, args.experimento,
        )


if __name__ == "__main__":
    main()
