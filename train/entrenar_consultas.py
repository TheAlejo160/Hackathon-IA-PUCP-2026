"""Ajusta un clasificador de términos en español exclusivo del visor."""
import json

import numpy as np

from app.consultas import MODELO, normalizar, rasgos

EJEMPLOS = {
    "temperatura": "temperatura temperaturas térmica térmico termómetro grados centígrados calor caluroso calurosa cálido fría frío frías fríos caliente templado enfriará",
    "viento": "viento vientos ventoso ventosa ventarrón sopla soplará soplando sople brisa brisas ventolera ventarrones",
    "humedad": "humedad humedades húmedo húmeda húmedos húmedas reseco reseca seco seca sequedad resequedad",
    "helada": "helada heladas helará hiela helarse helando escarcha escarchará congelación congelará congelarse congelamiento",
    "otro": "tiempo pronóstico parcela máximo mínimo promedio media medio alto bajo cuando cuál cómo quiero habrá tendrá temprano mañana tarde noche ahora hoy actual dentro horas fuerte débil mayor menor más menos estimado estará será precio promedio sol lluvia nieve ola cálculos medida parcela suelo presión ruta productos costa entender cómo entenderá menor mínimo máximo media promedia mediodía ambiente",
}


def entrenar():
    clases = list(EJEMPLOS)
    muestras = [(rasgos(normalizar(p)), i) for i, clave in enumerate(clases)
                for p in dict.fromkeys(EJEMPLOS[clave].split())]
    vocabulario = sorted(set.union(*(r for r, _ in muestras)))
    x = np.array([[g in r for g in vocabulario] for r, _ in muestras], dtype=float)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.eye(len(clases))[[i for _, i in muestras]]
    # Ridge en su forma dual: un sistema por muestra, no por rasgo.
    w = x.T @ np.linalg.solve(x @ x.T + 0.12 * np.eye(len(x)), y)
    return {"clases": clases, "pesos": dict(zip(vocabulario, w.round(5).tolist()))}


if __name__ == "__main__":
    MODELO.write_text(json.dumps(entrenar(), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Modelo de consultas guardado en {MODELO} ({MODELO.stat().st_size} bytes)")
