"""Prueba causal de mezclas V14 por canal y grupo horario UTC."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.modelo import ROOT
from train.experimento_v13 import diagnosticar_extremos
from train.experimento_v14 import cargar_bloques_hasta_v13
from train.mejorar import metricas
from train.probar_moe import VENTANAS

VENTANAS_V20 = ("2024050100", "2024051600", "2024060100", "2024061600", "2024062300")
VENTANA_DISENO = ("2024051600", "2024060100")
VENTANA_EVAL = ("2024061600", "2024062300")
GRUPOS_HORARIOS = 8
K_GRID = np.round(np.arange(0.85, 1.1501, 0.05), 2)
RIDGE_GRID = (0.01, 0.1, 1.0)
NOMBRES_CANALES = ("RH", "T", "U", "V")
PESO_RAMAS = np.array(
    [
        [0.60, 0.53, 0.53, 0.53],  # V11
        [0.03, 0.06, 0.06, 0.06],  # U2
        [0.06, 0.08, 0.08, 0.08],  # U3
        [0.10, 0.10, 0.10, 0.10],  # U4
        [0.16, 0.18, 0.18, 0.18],  # U5
        [0.05, 0.05, 0.05, 0.05],  # M1
    ],
    dtype=np.float64,
)
TOL_SKILL = 1e-5


def _cache_pred(ruta: Path) -> np.ndarray:
    with np.load(ruta, allow_pickle=False) as archivo:
        return archivo["pred"]


def cargar_ventanas(datos: Path, destino: Path) -> list[dict]:
    """Reconstruye V14 con el mismo loader causal y las cachés guardadas."""
    cache_v14 = ROOT / "salidas" / "experimentos_v14_mps" / "cache"
    cache_v12 = destino / ".." / "experimentos_v12_mps" / "cache"
    cache_v13 = destino / ".." / "experimentos_v13_mps" / "cache"
    _, _, _, _, _, _, bloques = cargar_bloques_hasta_v13(
        datos, cache_v12.resolve(), cache_v13.resolve(), incluir_adicional=True
    )
    salida = []
    for bloque in bloques:
        if bloque["corte"] not in VENTANAS_V20:
            continue
        sufijo = f"{bloque['corte']}-adicional" if bloque["adicional"] else bloque["corte"]
        if bloque["v13"] is None:
            raise ValueError(f"Faltan ramas base para {bloque['corte']}.")
        u5 = _cache_pred(cache_v14 / f"unet-U5_geo-{sufijo}.npz")
        m1 = _cache_pred(cache_v14 / f"m1-analog-{sufijo}.npz")
        pred = np.stack((bloque["v11"], bloque["u2"], bloque["u3"], bloque["u4"], u5, m1), axis=2)
        if pred.shape[0] != len(bloque["idx"]):
            raise ValueError(f"Alineación de caché incorrecta para {bloque['corte']}.")
        bloque["ramas"] = pred
        bloque["v14"] = mezclar(pred, PESO_RAMAS)
        salida.append(bloque)
    if tuple(b["corte"] for b in salida) != VENTANAS_V20:
        raise ValueError("Falta una de las cinco ventanas V20 requeridas.")
    return salida


def mezclar(ramas: np.ndarray, pesos: np.ndarray) -> np.ndarray:
    """Mezcla mapas (hora, celda, rama, canal) con pesos (rama, canal)."""
    if ramas.ndim != 4 or pesos.shape != (ramas.shape[2], ramas.shape[3]):
        raise ValueError("Dimensiones incompatibles para la mezcla.")
    return np.einsum("tprc,rc->tpc", ramas, pesos, optimize=True).astype(np.float32)


def _suficientes(ramas: np.ndarray, objetivo: np.ndarray, clima: np.ndarray,
                 grupo: np.ndarray, canal: int) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Suficientes estadísticas centradas en climatología para un canal/grupo."""
    x = ramas[..., canal].astype(np.float64, copy=False) - clima[..., canal, None]
    y = objetivo[..., canal].astype(np.float64, copy=False) - clima[..., canal]
    mascara = grupo[:, None]  # expandida sobre celdas
    x = x[mascara.repeat(x.shape[1], axis=1)].reshape(-1, x.shape[-1])
    y = y[mascara.repeat(y.shape[1], axis=1)].reshape(-1)
    if not len(y):
        raise ValueError("Sin muestras para un canal/grupo horario.")
    return x.T @ x / len(y), x.T @ y / len(y), float(y @ y / len(y)), len(y)


def ajustar_grupo(ramas: np.ndarray, objetivo: np.ndarray, clima: np.ndarray,
                  grupo: np.ndarray, canal: int, k: float, ridge: float) -> np.ndarray:
    """Ridge hacia los pesos V14, con suma de pesos igual a uno."""
    xtx, xty, _, _ = _suficientes(ramas, objetivo, clima, grupo, canal)
    escala = max(float(np.trace(xtx) / len(PESO_RAMAS)), 1e-12)
    sistema = (k * k * xtx + ridge * escala * np.eye(len(PESO_RAMAS)))
    derecha = k * xty + ridge * escala * PESO_RAMAS[:, canal]
    kkt = np.zeros((len(PESO_RAMAS) + 1, len(PESO_RAMAS) + 1), dtype=np.float64)
    kkt[:-1, :-1] = sistema
    kkt[:-1, -1] = 1.0
    kkt[-1, :-1] = 1.0
    return np.linalg.solve(kkt, np.r_[derecha, 1.0])[:-1]


def aplicar(ramas: np.ndarray, clima: np.ndarray, horas: np.ndarray,
            pesos: np.ndarray, k_canales: np.ndarray) -> np.ndarray:
    """Aplica mezcla por canal/grupo UTC y shrink por canal hacia climatología."""
    resultado = np.empty(ramas.shape[:2] + (ramas.shape[-1],), dtype=np.float32)
    grupos = np.asarray(horas, dtype=np.int64) % 24 // 3
    for canal in range(ramas.shape[-1]):
        mezcla = np.einsum("tpr,tr->tp", ramas[..., canal], pesos[grupos, canal], optimize=True)
        resultado[..., canal] = clima[..., canal] + k_canales[canal] * (mezcla - clima[..., canal])
    resultado[..., 0] = np.clip(resultado[..., 0], 0.0, 100.0)
    return resultado


def _horas_bloque(bloque: dict) -> np.ndarray:
    return np.asarray(bloque["horas"], dtype=np.int64)


def ajustar_causal(anteriores: list[dict], ridge: float) -> tuple[np.ndarray, np.ndarray]:
    if not anteriores:
        raise ValueError("No hay ventanas previas para ajustar.")
    pesos = np.empty((GRUPOS_HORARIOS, 4, len(PESO_RAMAS)), dtype=np.float64)
    ks = np.empty(4, dtype=np.float64)
    for canal in range(4):
        mejor_loss = float("inf")
        mejor_k = None
        for k in K_GRID:
            perdida = 0.0
            por_grupo = []
            for grupo_hora in range(GRUPOS_HORARIOS):
                gram = np.zeros((len(PESO_RAMAS), len(PESO_RAMAS)), dtype=np.float64)
                prod = np.zeros(len(PESO_RAMAS), dtype=np.float64)
                y2 = 0.0
                n = 0
                for b in anteriores:
                    mascara = (_horas_bloque(b) % 24 // 3) == grupo_hora
                    if not mascara.any():
                        continue
                    a, c, d, ni = _suficientes(b["ramas"][mascara], b["y"][mascara],
                                               b["clima"][mascara], np.ones(mascara.sum(), dtype=bool), canal)
                    gram += a * ni
                    prod += c * ni
                    y2 += d * ni
                    n += ni
                if not n:
                    por_grupo.append(PESO_RAMAS[:, canal].copy())
                    continue
                gram /= n
                prod /= n
                escala = max(float(np.trace(gram) / len(PESO_RAMAS)), 1e-12)
                sistema = k * k * gram + ridge * escala * np.eye(len(PESO_RAMAS))
                derecha = k * prod + ridge * escala * PESO_RAMAS[:, canal]
                kkt = np.zeros((len(PESO_RAMAS) + 1, len(PESO_RAMAS) + 1), dtype=np.float64)
                kkt[:-1, :-1] = sistema
                kkt[:-1, -1] = 1.0
                kkt[-1, :-1] = 1.0
                w = np.linalg.solve(kkt, np.r_[derecha, 1.0])[:-1]
                por_grupo.append(w)
                perdida += n * max(float(k * k * (w @ gram @ w) - 2 * k * (w @ prod) + y2), 0.0)
            if perdida < mejor_loss:
                mejor_loss, mejor_k, pesos_candidato = perdida, float(k), por_grupo
        ks[canal] = mejor_k
        pesos[:, canal, :] = np.asarray(pesos_candidato)
    return pesos, ks


def metricas_detalladas(pred: np.ndarray, y: np.ndarray, clima: np.ndarray) -> dict:
    skill, rmse = metricas(pred, y, clima)
    error = pred - y
    bias = error.mean(axis=(0, 1), dtype=np.float64)
    return {
        "skill": float(skill),
        "rmse": {n: float(rmse[n]) for n in NOMBRES_CANALES},
        "sesgo": {n: float(v) for n, v in zip(NOMBRES_CANALES, bias)},
        "extremos": diagnosticar_extremos(pred, y),
    }


def evaluar_bloque(bloque: dict, pred: np.ndarray, referencia: np.ndarray) -> dict:
    salida = {}
    for nombre, mascara in (("horario_csv", _horas_bloque(bloque) % 3 == 0),
                            ("todas_las_horas", np.ones(len(bloque["horas"]), dtype=bool))):
        nuevo = metricas_detalladas(pred[mascara], bloque["y"][mascara], bloque["clima"][mascara])
        base = metricas_detalladas(referencia[mascara], bloque["y"][mascara], bloque["clima"][mascara])
        nuevo["delta_skill"] = nuevo["skill"] - base["skill"]
        nuevo["delta_rmse_pct"] = {
            c: 100.0 * (nuevo["rmse"][c] / base["rmse"][c] - 1.0) for c in NOMBRES_CANALES
        }
        nuevo["v14"] = base
        salida[nombre] = nuevo
    return salida


def verificar_v14(bloques: list[dict], reporte: dict) -> dict:
    clave = "U2+U3+U4+U5+M1_ch"
    rows = reporte["detalle"][clave]
    verificados = {}
    for b in bloques:
        if b["corte"] == "2024050100":
            continue
        for tramo, mascara in (("horario CSV", _horas_bloque(b) % 3 == 0),
                               ("todas las horas", np.ones(len(b["horas"]), dtype=bool))):
            fila = next(x for x in rows if x["corte"] == b["corte"] and x["tramo"] == tramo)
            skill, _ = metricas(b["v14"][mascara], b["y"][mascara], b["clima"][mascara])
            if abs(skill - fila["v14"]) > TOL_SKILL:
                raise AssertionError(f"Skill V14 no coincide en {b['corte']} / {tramo}: {skill} vs {fila['v14']}")
            verificados[f"{b['corte']}:{tramo}"] = skill
    return verificados


def _validar_alpha(bloques: list[dict], ridge: float) -> tuple[float, dict]:
    puntuaciones = {}
    for corte in VENTANA_DISENO:
        b = next(x for x in bloques if x["corte"] == corte)
        anteriores = [x for x in bloques if x["corte"] < corte]
        pesos, ks = ajustar_causal(anteriores, ridge)
        pred = aplicar(b["ramas"], b["clima"], b["horas"], pesos, ks)
        puntuaciones[corte] = evaluar_bloque(b, pred, b["v14"])["horario_csv"]["delta_skill"]
    return float(np.mean(list(puntuaciones.values()))), puntuaciones


def ejecutar(datos: Path = ROOT / "data", destino: Path = ROOT / "salidas" / "experimentos_v20") -> dict:
    destino.mkdir(parents=True, exist_ok=True)
    bloques = cargar_ventanas(datos, destino)
    reporte = json.loads((ROOT / "salidas/experimentos_v14_mps/resultados_v14_ensamble_12.json").read_text())
    v14_verificado = verificar_v14(bloques, reporte)

    seleccion = {str(alpha): _validar_alpha(bloques, alpha) for alpha in RIDGE_GRID}
    ridge = max(RIDGE_GRID, key=lambda a: seleccion[str(a)][0])
    resultados = {}
    detalle = {}
    for corte in VENTANAS_V20[1:]:
        b = next(x for x in bloques if x["corte"] == corte)
        anteriores = [x for x in bloques if x["corte"] < corte]
        pesos, ks = ajustar_causal(anteriores, ridge)
        pred = aplicar(b["ramas"], b["clima"], b["horas"], pesos, ks)
        detalle[corte] = evaluar_bloque(b, pred, b["v14"])
        resultados[corte] = {
            "clase": "diseno" if corte in VENTANA_DISENO else "desarrollo_reutilizado",
            "k_por_canal": dict(zip(NOMBRES_CANALES, map(float, ks))),
            "pesos_por_grupo_canal": {
                str(g): {c: list(map(float, pesos[g, i])) for i, c in enumerate(NOMBRES_CANALES)}
                for g in range(GRUPOS_HORARIOS)
            },
            "metricas": detalle[corte],
        }

    pesos_finales, k_final = ajustar_causal(bloques, ridge)
    gates = []
    for corte in VENTANAS_V20[1:]:
        for tramo, medida in detalle[corte].items():
            gates.append(medida["delta_skill"] > 0.0003 and all(x <= 0.5 for x in medida["delta_rmse_pct"].values()))
    salida = {
        "experimento": "V20 mezcla por canal y grupo UTC de 3 horas con shrink a climatologia",
        "dispositivo": "CPU NumPy",
        "ventanas": list(VENTANAS_V20),
        "ventanas_diseno": list(VENTANA_DISENO),
        "ventanas_eval_desarrollo_reutilizado": list(VENTANA_EVAL),
        "grupos_horarios_utc": [f"{3*g:02d}-{3*g+2:02d}" for g in range(GRUPOS_HORARIOS)],
        "canales": list(NOMBRES_CANALES),
        "ramas": ["V11", "U2", "U3", "U4", "U5", "M1"],
        "pesos_v14": PESO_RAMAS.tolist(),
        "ridge_grid": list(RIDGE_GRID),
        "ridge_elegido": ridge,
        "k_grid": K_GRID.tolist(),
        "seleccion_ridge": {a: {"delta_skill_medio": val[0], "detalle": val[1]} for a, val in seleccion.items()},
        "verificacion_skill_v14": v14_verificado,
        "resultados": resultados,
        "gate": {"pasa": bool(gates) and all(gates), "criterio_skill_por_corte_y_tramo": "> 0.0003",
                 "criterio_rmse_pct_max": "no empeorar ningun canal en mas de 0.5%",
                 "comprobaciones": len(gates)},
        "pesos_finales_ajustados_en_todas_las_ventanas": {
            "k_por_canal": dict(zip(NOMBRES_CANALES, map(float, k_final))),
            "pesos_por_grupo_canal": {
                str(g): {c: list(map(float, pesos_finales[g, i])) for i, c in enumerate(NOMBRES_CANALES)}
                for g in range(GRUPOS_HORARIOS)
            },
        },
        "nota": "Jun16 y Jun23 son ventanas de desarrollo reutilizado; no validacion ciega ni evidencia de Kaggle.",
    }
    ruta = destino / "resultados_v20.json"
    ruta.write_text(json.dumps(salida, indent=2), encoding="utf-8")
    for corte in VENTANAS_V20[1:]:
        csv = detalle[corte]["horario_csv"]
        dr = csv["delta_rmse_pct"]
        print(f"{corte}: delta skill={csv['delta_skill']:+.6f}; "
              f"dRMSE% RH={dr['RH']:+.3f} T={dr['T']:+.3f} U={dr['U']:+.3f} V={dr['V']:+.3f}")
    print(f"Gate: {'PASA' if salida['gate']['pasa'] else 'NO PASA'}; informe: {ruta}")
    return salida


if __name__ == "__main__":
    ejecutar()
