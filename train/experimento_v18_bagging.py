"""Compara V14 MPS con tres semillas por rama U2–U5 y exporta solo si aprueba."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from app.calibracion import describir_relieve
from app.modelo import ROOT, horas_utc, ventanas
from app.modelo_hibrido import ModeloHibrido
from train.calibrar_residuos import cargar
from train.cnn_regional import dispositivo_entrenamiento
from train.entrenar import VARIABLES, exportar_csv
from train.entrenar_v13 import (
    SEMILLA_U2, SEMILLA_U3, SEMILLA_U4, compactar_v13_float16,
    entrenar_u2_oficial, entrenar_u3_oficial, entrenar_u4_oficial,
    predecir_u2_numpy, predecir_u3_numpy, predecir_u4_numpy, verificar_csv,
)
from train.entrenar_v14 import (
    PESO_V14_M1, PESO_V14_U2, PESO_V14_U3, PESO_V14_U4, PESO_V14_U5,
    SEMILLA_U5, entrenar_u5_oficial, predecir_m1_numpy, predecir_u5_numpy,
)
from train.entrenar_v15 import verificar_paridad_csv_v14
from train.experimento_v12 import entrenar_unet_anclado
from train.experimento_v13 import diagnosticar_extremos, entrenar_u4_sat_viento, entrenar_unet_completo
from train.experimento_v14 import cargar_bloques_hasta_v13, entrenar_u5_geo
from train.experimento_v15 import validar_pesos_v14
from train import experimento_v17 as v17
from train.probar_moe import VENTANAS
from train.sectorizar import FIN_OFICIAL

SALIDAS = ROOT / "salidas"
CACHES = tuple(SALIDAS / f"experimentos_v{version}_mps" / "cache" for version in (12, 13, 14))
BASE_V11 = ROOT / "models" / "cordillera_v11.npz"
BASE_V10 = ROOT / "models" / "cordillera_v10.npz"
BASE_V14 = SALIDAS / "candidato_v14_mps" / "cordillera_v14.npz"
CORRECCION_V17 = SALIDAS / "candidato_v17_mps" / "correccion_v17.npz"
CSV_V17 = CORRECCION_V17.with_name("submission_v17.csv")
INFORME_V14 = CACHES[2].parent / "resultados_v14_ensamble_12.json"
PERFIL_V14 = "U2+U3+U4+U5+M1_ch"
CORTES = ("2024061600", "2024060100")
TRAMOS = ("horario CSV", "control", "todas las horas")
TRAMOS_POR_CORTE = {
    "2024061600": TRAMOS,
    "2024060100": ("horario CSV", "todas las horas"),
}
DELTA_MINIMO = 0.0005
REGRESION_MAXIMA = 0.005
DESPLAZAMIENTOS = (10_000, 20_000)
PESOS = dict(u2=PESO_V14_U2, u3=PESO_V14_U3, u4=PESO_V14_U4, u5=PESO_V14_U5, m1=PESO_V14_M1)
# Desplazamientos de cada fold del generador histórico de la caché.
SEMILLAS = dict(u2=(SEMILLA_U2, 19), u3=(SEMILLA_U3, 19), u4=(SEMILLA_U4, 23), u5=(SEMILLA_U5, 29))
ENTRENADORES = dict(
    u2=entrenar_unet_completo, u3=entrenar_unet_anclado, u4=entrenar_u4_sat_viento, u5=entrenar_u5_geo,
)
ENTRENADORES_FINALES = dict(
    u2=entrenar_u2_oficial, u3=entrenar_u3_oficial, u4=entrenar_u4_oficial, u5=entrenar_u5_oficial,
)
PREDICTORES = dict(u2=predecir_u2_numpy, u3=predecir_u3_numpy, u4=predecir_u4_numpy, u5=predecir_u5_numpy)


def semillas_rama(rama, corte=None):
    base, salto = SEMILLAS[rama]
    if corte is not None:
        base += salto * VENTANAS.index(corte)
    return (base, *(base + offset for offset in DESPLAZAMIENTOS))


def mezclar_v14(v11, ramas):
    pred = v11.copy()
    for rama, peso in PESOS.items():
        pred += peso * (ramas[rama] - v11)
    pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
    return pred


def media_semillas(original, adicionales):
    if len(adicionales) != len(DESPLAZAMIENTOS):
        raise ValueError("Se requieren dos semillas adicionales por rama.")
    total = original.copy()
    for pred in adicionales:
        if pred.shape != original.shape or not np.isfinite(pred).all():
            raise ValueError("Mapa de una semilla inválido.")
        total += pred
    return total / (1 + len(DESPLAZAMIENTOS))


def _canales(valores):
    return dict(zip(VARIABLES, map(float, valores)))


def _metricas(pred, wrf, rmse_clima):
    error = pred - wrf
    rmse = np.sqrt(np.mean(error ** 2, axis=(0, 1), dtype=np.float64))
    skill = 1.0 - rmse / rmse_clima
    return {
        "skill": float(1.0 - (rmse / rmse_clima).mean()),
        "skill_canal": _canales(skill),
        "rmse": _canales(rmse),
        "sesgo": _canales(error.mean(axis=(0, 1), dtype=np.float64)),
        "extremos": diagnosticar_extremos(pred, wrf),
    }


def evaluar_tramos(bloque, v14, bagging=None):
    csv = bloque["horas"] % 3 == 0
    mascaras = (csv, csv & bloque["control"], np.ones(len(csv), dtype=bool))
    filas = []
    for tramo, mascara in zip(TRAMOS, mascaras):
        if not mascara.any():
            continue
        wrf = bloque["y"][mascara]
        clima = bloque["clima"][mascara]
        rmse_clima = np.sqrt(np.mean((clima - wrf) ** 2, axis=(0, 1), dtype=np.float64))
        base = _metricas(v14[mascara], wrf, rmse_clima)
        fila = {
            "corte": bloque["corte"], "tramo": tramo, "horas": int(mascara.sum()),
            "rmse_climatologia": _canales(rmse_clima), "v14": base,
            "bagging": None, "delta_skill": None, "delta_rmse": None, "delta_rmse_relativo": None,
        }
        if bagging is not None:
            candidato = _metricas(bagging[mascara], wrf, rmse_clima)
            deltas = {canal: candidato["rmse"][canal] - base["rmse"][canal] for canal in VARIABLES}
            fila.update(
                bagging=candidato, delta_skill=candidato["skill"] - base["skill"],
                delta_rmse=deltas,
                delta_rmse_relativo={k: deltas[k] / base["rmse"][k] for k in VARIABLES},
            )
        filas.append(fila)
    return filas


def aprobar(filas, cortes):
    esperados = {(corte, tramo) for corte in cortes for tramo in TRAMOS_POR_CORTE[corte]}
    claves = {(fila["corte"], fila["tramo"]) for fila in filas}
    if not esperados or claves != esperados or len(claves) != len(filas):
        return False
    return all(
        fila["delta_skill"] is not None and np.isfinite(fila["delta_skill"])
        and fila["delta_skill"] > DELTA_MINIMO
        and fila["delta_rmse_relativo"].keys() == set(VARIABLES)
        and all(np.isfinite(delta) and delta <= REGRESION_MAXIMA
                for delta in fila["delta_rmse_relativo"].values())
        for fila in filas
    )


def _huellas(rutas):
    return {str(ruta.relative_to(ROOT) if ruta.is_relative_to(ROOT) else ruta): v17.sha256(ruta) for ruta in rutas}


def _leer_json(ruta):
    return json.loads(ruta.read_text(encoding="utf-8"))


def _guardar_json(ruta, informe):
    tmp = ruta.with_suffix(".tmp")
    tmp.write_text(json.dumps(informe, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(ruta)


def _guardar_npz(ruta, **estado):
    tmp = ruta.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **estado)
    tmp.replace(ruta)


def _rutas_v14(caches, corte):
    v12, v13, v14 = caches
    u2 = v12 / f"unet-U2_unet32_extremos-{corte}.npz"
    return {
        "u2": u2 if u2.is_file() else v13 / u2.name,
        "u3": v12 / f"unet-U3_unet24_anclado-{corte}.npz",
        "u4": v13 / f"unet-U4_sat_viento-{corte}.npz",
        "u5": v14 / f"unet-U5_geo-{corte}.npz",
        "m1": v14 / f"m1-analog-{corte}.npz",
    }


def _control_v14(bloque, rutas, n_ent, historico):
    ramas = {}
    for rama, ruta in rutas.items():
        with np.load(ruta, allow_pickle=False) as archivo:
            pred = archivo["pred"]
            costo = json.loads(str(archivo["costo"]))
        if pred.shape != bloque["y"].shape or not np.isfinite(pred).all() or costo["n_ent"] != n_ent:
            raise ValueError(f"Caché causal V14 incompatible: {ruta}")
        ramas[rama] = pred

    base = mezclar_v14(bloque["v11"], ramas)
    filas = evaluar_tramos(bloque, base)
    for fila in filas:
        referencia = historico[bloque["corte"], fila["tramo"]]
        if (not np.isclose(fila["v14"]["skill"], referencia["v14"], rtol=0, atol=1e-10)
                or any(round(rmse, 5) != referencia["rmse_v14"][canal]
                       for canal, rmse in fila["v14"]["rmse"].items())):
            raise ValueError(f"El control no reproduce V14: {bloque['corte']} {fila['tramo']}")
    return ramas, base, filas


def _mps():
    os.environ.setdefault("CORDILLERA_TORCH_DEVICE", "mps")
    if os.environ["CORDILLERA_TORCH_DEVICE"] != "mps":
        raise ValueError("El experimento V18 requiere CORDILLERA_TORCH_DEVICE=mps.")
    dispositivo = dispositivo_entrenamiento()
    torch.ones(1, device=dispositivo).cpu()
    return dispositivo


def _cache_causal(ruta, entrenador, entrada, idx, corte, semilla, dispositivo, firma):
    if ruta.is_file():
        with np.load(ruta, allow_pickle=False) as archivo:
            if str(archivo["firma"]) == firma:
                return archivo["pred"], json.loads(str(archivo["costo"]))
    print(f"Entrenando {ruta.stem}", flush=True)
    pred, costo = entrenador(*entrada, corte, idx, semilla=semilla, dispositivo=dispositivo)
    if pred.shape != (len(idx), entrada[4].shape[1], 4) or not np.isfinite(pred).all():
        raise ValueError(f"Predicción causal inválida para {ruta.stem}")
    _guardar_npz(ruta, pred=pred, costo=json.dumps(costo), firma=firma)
    torch.mps.empty_cache()
    return pred, costo


def evaluar(datos, destino, cortes):
    inicio = perf_counter()
    rutas_datos = tuple(datos / nombre for nombre in ("train.npz", "static.npz"))
    fuentes = tuple(Path(__file__).with_name(nombre) for nombre in (
        "experimento_v18_bagging.py", "experimento_v12.py", "experimento_v13.py",
        "experimento_v14.py", "entrenar_v13.py", "entrenar_v14.py", "cnn_regional.py",
    ))
    huellas = _huellas((*rutas_datos, *fuentes, BASE_V14, INFORME_V14))
    rutas_mapas = [CACHES[0] / f"mapas-{corte}.npz" for corte in VENTANAS]
    rutas_ramas = {
        corte: _rutas_v14(CACHES, corte) for corte in VENTANAS[2:]
    }
    huellas_cache = _huellas((*rutas_mapas, *(r for rutas in rutas_ramas.values() for r in rutas.values())))
    historico = {
        (fila["corte"], fila["tramo"]): fila
        for fila in _leer_json(INFORME_V14)["detalle"][PERFIL_V14] if not fila["adicional"]
    }
    g, terreno, t, x, h, y, bloques = cargar_bloques_hasta_v13(datos, *CACHES[:2], False)
    bloques = {b["corte"]: b for b in bloques if b["corte"] in cortes and b["evaluar"]}
    if tuple(sorted(bloques)) != tuple(sorted(cortes)) or np.any(t[1:] <= t[:-1]):
        raise ValueError("Cortes ausentes o timestamps desordenados.")
    controles = {}
    filas = {}
    for corte in cortes:
        n_ent = int(np.searchsorted(t, corte))
        ramas, base, filas[corte] = _control_v14(bloques[corte], rutas_ramas[corte], n_ent, historico)
        controles[corte] = ramas, base
        print(f"{corte} V14 CSV {filas[corte][0]['v14']['skill']:.8f}", flush=True)

    informe = {
        "run_id": datetime.now(timezone.utc).isoformat(),
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "hipotesis": "Reducir la varianza de las ramas U2–U5 con tres semillas por rama.",
        "protocolo": "Cortes de desarrollo explorados. V11 y M1 fijos. WRF de ajuste anterior a cada corte.",
        "dispositivo_solicitado": "mps", "torch": torch.__version__,
        "mps_disponible": torch.backends.mps.is_available(),
        "configuracion": {
            "cortes": list(cortes), "tramos_por_corte": {c: TRAMOS_POR_CORTE[c] for c in cortes},
            "pesos": {k: v.tolist() for k, v in PESOS.items()},
            "semillas": {c: {r: semillas_rama(r, c) for r in ENTRENADORES} for c in cortes},
            "delta_skill_estrictamente_mayor_a": DELTA_MINIMO, "regresion_rmse_maxima": REGRESION_MAXIMA,
        },
        "sha256": huellas, "sha256_cache_v14": huellas_cache, "entrenamientos": {},
    }
    ruta_informe = destino / "resultados_v18.json"

    def registrar(estado, error=None):
        detalle = [fila for corte in cortes for fila in filas[corte]]
        informe.update(
            detalle=detalle, segundos=round(perf_counter() - inicio, 2),
            resumen={
                "estado": estado, "aceptado": estado == "medido" and aprobar(detalle, cortes),
                "tramos_medidos": sum(f["bagging"] is not None for f in detalle), "error": error,
            },
        )
        _guardar_json(ruta_informe, informe)

    try:
        dispositivo = _mps()
    except RuntimeError as error:
        registrar("bloqueado_mps", str(error))
        print(f"{error} Control V14 documentado en {ruta_informe}.", flush=True)
        return False

    informe["mps_memoria_recomendada_bytes"] = torch.mps.recommended_max_memory()
    cache = destino / "cache"
    cache.mkdir(exist_ok=True)
    try:
        for corte in cortes:
            bloque = bloques[corte]
            n_ent = int(np.searchsorted(t, corte))
            # Las ramas necesitan GFS de validación, pero solo se entrega WRF anterior al corte.
            entrada = g, terreno, x, h, y[:n_ent], t
            ramas, base = controles[corte]
            promedio = ramas.copy()
            for rama, entrenador in ENTRENADORES.items():
                nuevas = []
                for semilla in semillas_rama(rama, corte)[1:]:
                    ruta = cache / f"{corte}-{rama}-{semilla}.npz"
                    firma = json.dumps([huellas, str(torch.__version__), corte, rama, semilla], sort_keys=True)
                    pred, costo = _cache_causal(
                        ruta, entrenador, entrada, bloque["idx"], corte, semilla, dispositivo, firma,
                    )
                    if costo["n_ent"] != n_ent:
                        raise ValueError(f"Cantidad de horas de entrenamiento inesperada en {ruta}.")
                    nuevas.append(pred)
                    informe["entrenamientos"][ruta.stem] = {
                        **costo, "sha256": v17.sha256(ruta), "ultima_hora_entrenada": str(t[n_ent - 1]),
                    }
                promedio[rama] = media_semillas(ramas[rama], nuevas)
            filas[corte] = evaluar_tramos(bloque, base, mezclar_v14(bloque["v11"], promedio))
            csv = filas[corte][0]
            print(f"{corte} | delta skill {csv['delta_skill']:+.8f} | "
                  + " ".join(f"{k} {v:+.6f}" for k, v in csv["delta_rmse"].items()), flush=True)
            registrar("en_curso")
    except Exception as error:
        registrar("error", str(error))
        raise
    registrar("medido")
    print(informe["resumen"], flush=True)
    return True


def aplicar_v17(g, x, h, tiempos, base, u5, estado_v10, correccion):
    """Aplica los dos regímenes originales de V17 a un ensamble dado."""
    modelo_h0, modelo_rff = correccion
    gfs, grad_ns, grad_ew = v17.preparar_gfs(g, x)
    tendencia = gfs - v17.interpolar_paso(g, x[:, 0])
    v10, expertos = v17._predecir_expertos_v10(g, estado_v10, x, h, tiempos)
    pred = base.copy()
    h0 = h == 0
    if h0.any():
        ridge = v17.predecir_h0(np.flatnonzero(h0), gfs, grad_ns, grad_ew, modelo_h0)
        pred[h0] = v17.PESO_H0 * ridge + v17.PESO_U5_H0 * u5[h0]
    if (~h0).any():
        residual = v17.predecir_rff(
            np.flatnonzero(~h0), h, describir_relieve(g), gfs, grad_ns, grad_ew,
            tendencia, v10, expertos, modelo_rff,
        )
        pred[~h0] += v17.ALPHA_RFF * np.clip(residual, -1.5 * v17.ESCALAS, 1.5 * v17.ESCALAS)
    pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
    return pred


def _estado_final(ruta, rama, entrada, semilla, dispositivo, estado_v14, firma):
    if ruta.is_file():
        with np.load(ruta, allow_pickle=False) as archivo:
            if str(archivo["firma"]) == firma:
                return {k: archivo[k] for k in archivo.files if k != "firma" and k != "segundos"}
    if rama == "u5":
        _, estado, _, segundos = entrenar_u5_oficial(*entrada, dispositivo, semilla=semilla)
    else:
        _, estado, segundos = ENTRENADORES_FINALES[rama](*entrada, dispositivo, semilla=semilla)
        if rama in ("u3", "u4"):
            clima = estado_v14["ancla_clima"] + estado_v14["v13_clima_des_delta"].astype(np.float32)
            if not np.allclose(estado[f"v13_{rama}_clima_des"], clima, atol=2e-2):
                raise ValueError(f"La climatología de {rama} no coincide con V14.")
        anclas = {k: estado_v14[k] for k in ("reg_clima", "ancla_clima")}
        estado = {k: v for k, v in compactar_v13_float16(anclas | estado).items() if k not in anclas}
    _guardar_npz(ruta, **estado, firma=firma, segundos=segundos)
    return estado


def exportar(datos, experimento, destino):
    informe = _leer_json(experimento / "resultados_v18.json")
    cortes = tuple(informe["configuracion"]["cortes"])
    if (cortes not in (CORTES, CORTES[:1]) or informe["resumen"]["aceptado"] is not True
            or informe["mps_disponible"] is not True or not aprobar(informe["detalle"], cortes)):
        raise ValueError("V18 requiere un resultado causal MPS aprobado antes de exportar.")
    huellas = informe["sha256"] | informe["sha256_cache_v14"]
    if (_huellas(ROOT / ruta for ruta in huellas) != huellas
            or any(str(r.relative_to(ROOT) if r.is_relative_to(ROOT) else r) not in huellas
                   for r in (datos / "train.npz", datos / "static.npz"))):
        raise ValueError("Los datos, cachés o fuentes ya no coinciden con el resultado causal V18.")

    dispositivo = _mps()
    destino.mkdir(parents=True, exist_ok=True)
    csv = destino / "submission_v18.csv"
    verificacion = destino / "verificacion_v18.json"
    if csv.exists() or verificacion.exists():
        raise FileExistsError(f"Ya existe una exportación en {destino}.")
    referencia = _leer_json(CORRECCION_V17.with_name("verificacion_v17.json"))
    insumos = _huellas([BASE_V10, BASE_V11, BASE_V14, CORRECCION_V17, datos / "test.npz",
                       datos / "sample_submission.csv"])
    digest_v14, digest_v10 = v17.sha256(BASE_V14), v17.sha256(BASE_V10)
    if v17.sha256(CORRECCION_V17) != referencia["correccion_v17_sha256"]:
        raise ValueError("La corrección V17 no coincide con su verificación.")
    correccion = v17._cargar_estado(CORRECCION_V17, digest_v14, digest_v10)

    g, _, _, t_ent, _, x_ent, h_ent, y = cargar(datos)
    if len(t_ent) != 2935 or max(t_ent) >= FIN_OFICIAL:
        raise ValueError("Se requieren las 2 935 horas oficiales de entrenamiento.")
    with np.load(datos / "test.npz", allow_pickle=False) as archivo:
        tiempos = archivo["times"]
        if len(tiempos) != 792 or min(tiempos) <= max(t_ent):
            raise ValueError("Horas oficiales de test inválidas o solapadas.")
        x = ventanas(archivo["X"], tiempos)
    h = horas_utc(tiempos)
    with np.load(BASE_V14, allow_pickle=False) as archivo:
        validar_pesos_v14(archivo)
        estado_v14 = dict(archivo)
    with np.load(BASE_V11, allow_pickle=False) as archivo:
        v11 = ModeloHibrido(g, dict(archivo), "numpy").predecir(x, tiempos)
    with np.load(BASE_V10, allow_pickle=False) as archivo:
        estado_v10 = dict(archivo)

    originales = {r: f(g, estado_v14, x, h) for r, f in PREDICTORES.items()}
    originales["m1"] = predecir_m1_numpy(g, estado_v14, x, h)
    v14_original = mezclar_v14(v11, originales)
    verificar_paridad_csv_v14(
        datos, BASE_V14.with_name("submission_v14.csv"), v14_original, tiempos, g.forma,
    )
    v17_original = aplicar_v17(g, x, h, tiempos, v14_original, originales["u5"], estado_v10, correccion)
    verificar_paridad_csv_v14(datos, CSV_V17, v17_original, tiempos, g.forma)

    entrada = g, describir_relieve(g), x_ent, h_ent, y, t_ent
    estados = destino / "estados"
    estados.mkdir(exist_ok=True)
    rutas = []
    promedio = originales.copy()
    for rama, predictor in PREDICTORES.items():
        nuevas = []
        for semilla in semillas_rama(rama)[1:]:
            ruta = estados / f"{rama}-{semilla}.npz"
            firma = json.dumps([huellas, insumos, str(torch.__version__), rama, semilla], sort_keys=True)
            estado = _estado_final(ruta, rama, entrada, semilla, dispositivo, estado_v14, firma)
            rutas.append(ruta)
            torch.mps.empty_cache()
            nuevas.append(predictor(g, estado_v14 | estado, x, h))
        promedio[rama] = media_semillas(originales[rama], nuevas)

    base = mezclar_v14(v11, promedio)
    pred = aplicar_v17(g, x, h, tiempos, base, promedio["u5"], estado_v10, correccion)
    with TemporaryDirectory(prefix=".v18-", dir=destino) as tmp:
        temporal = Path(tmp)
        exportar_csv(datos, temporal / csv.name, pred, tiempos, g.forma)
        control = verificar_csv(datos, temporal / csv.name)
        _guardar_json(temporal / verificacion.name, {
            "base_v14_y_v17_reproducidos": True, "horas_entrenamiento": len(t_ent),
            "horas_test": len(tiempos), "semillas": {r: semillas_rama(r) for r in PREDICTORES},
            "sha256": insumos | _huellas(rutas), "csv_sha256": v17.sha256(temporal / csv.name),
            "resultado_causal_sha256": v17.sha256(experimento / "resultados_v18.json"),
            "verificacion_csv": control,
        })
        (temporal / csv.name).replace(csv)
        (temporal / verificacion.name).replace(verificacion)
    print(f"{csv} | SHA-256 {v17.sha256(csv)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=ROOT / "data")
    parser.add_argument("--destino", type=Path, default=SALIDAS / "experimentos_v18_mps")
    parser.add_argument("--destino-candidato", type=Path, default=SALIDAS / "candidato_v18_mps")
    parser.add_argument("--solo-principal", action="store_true", help="Evalúa solo el corte del 16 de junio.")
    parser.add_argument("--exportar", action="store_true", help="Exporta tras aprobar el gate causal.")
    args = parser.parse_args()
    args.destino.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with (args.destino / ".ejecucion.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.exportar:
            exportar(args.datos.resolve(), args.destino, args.destino_candidato)
        elif not evaluar(args.datos.resolve(), args.destino, CORTES[:1] if args.solo_principal else CORTES):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
