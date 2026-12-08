"""Compara expertos y correcciones de residuos fuera de muestra."""
import argparse
import json
from pathlib import Path

import numpy as np

from app.modelo import ROOT
from app.modelo_hibrido import ModeloHibrido, atributos_expertos as atributos, interpolar_gfs
from train.afinar_horas import ajustar_horas
from train.anclar import preparar_validacion
from train.aprender_afinidad import ajustar_especialista
from train.calibrar_residuos import CORTES, cargar
from train.estructuras_aprendizaje import ArbolBinarioExpertos, HojaExperto, HistorialEnlazado, NodoDecision
from train.mejorar import metricas

VENTANAS = ("2024040100", "2024041600", "2024050100", "2024051600", "2024060100", "2024061600")
VARIABLES = ("humedad GFS", "temperatura GFS", "rapidez GFS", "altitud", "fase diaria")
ESCALAS = np.array([15., 4., 4., 4.], dtype=np.float32)


def obtener_mapas(datos, destino, corte, fin=None):
    ruta = destino / (f"mapas-{corte}.npz" if fin is None else f"mapas-{corte}-{fin}.npz")
    if ruta.exists():
        with np.load(ruta, allow_pickle=False) as f:
            return f["v10"], f["expertos"]
    g, t, x, h, y, ent, dias, _, v7, ancla = preparar_validacion(datos, corte)
    v8 = v7 | ancla
    v9 = v8 | ajustar_especialista(g, x, h, y, ent, dias, v8)
    v10 = v9 | ajustar_horas(g, x, h, y, ent, dias, v9)
    if fin is None:
        fin = CORTES[CORTES.index(corte) + 1]
    idx = np.flatnonzero((t >= corte) & (t < fin))
    m = ModeloHibrido(g, v10, "numpy")
    base = m.predecir(x[idx], t[idx])
    horario = np.concatenate([m.predecir_campos_regionales(x[i], h[i])[3]
                              for i in np.array_split(idx, (len(idx) + 23) // 24)])
    horario[..., (0, 2)] = base[..., (0, 2)]
    expertos = np.stack([ModeloHibrido(g, v8, "numpy").predecir(x[idx], t[idx]),
                         ModeloHibrido(g, v9, "numpy").predecir(x[idx], t[idx]), horario], axis=-1)
    np.savez(ruta, v10=base, expertos=expertos)
    return base, expertos


def ajustar_hoja(delta, error, limite, lam):
    num = (delta * error[:, None]).mean(0, dtype=np.float64)
    den = (delta ** 2).mean(0, dtype=np.float64) + lam
    w = (num / den).clip(0, limite)
    ganancia = 2 * w * num - w * w * den
    j = int(ganancia.argmax())
    return j, float(w[j]), float(ganancia[j])


def ajustar_arbol(f, d, e, limite, lam):
    raiz = ajustar_hoja(d, e, limite, lam)
    mejor = (raiz[2], ArbolBinarioExpertos(HojaExperto(*raiz[:2])))
    for col, niveles in enumerate(np.quantile(f, [.3, .5, .7], axis=0).T):
        for q in niveles:
            izq = f[:, col] <= q
            medida = izq.mean()
            if not .20 <= medida <= .80:
                continue
            a = ajustar_hoja(d[izq], e[izq], limite, lam)
            b = ajustar_hoja(d[~izq], e[~izq], limite, lam)
            mejora = medida * a[2] + (1 - medida) * b[2]
            if mejora > mejor[0]:
                mejor = mejora, ArbolBinarioExpertos(
                    NodoDecision(
                        col,
                        float(q),
                        HojaExperto(*a[:2]),
                        HojaExperto(*b[:2]),
                    )
                )
    return mejor[1]


def extremos(pred, wrf):
    viento = np.hypot(wrf[..., 2], wrf[..., 3]) >= 8
    grupos = (("RH seca", 0, wrf[..., 0] < 30),
              ("RH saturada", 0, wrf[..., 0] >= 90),
              ("U en viento intenso", 2, viento),
              ("V en viento intenso", 3, viento))
    resultado = {}
    for nombre, canal, mascara in grupos:
        error = (pred[..., canal] - wrf[..., canal])[mascara]
        if error.size:
            resultado[nombre] = dict(n=int(error.size), sesgo=float(error.mean()),
                                     rmse=float(np.sqrt(np.mean(error ** 2))))
    return resultado


def rasgos_residuales(grilla, x, h, base):
    pronostico = (base - np.array([70, 280, 0, 0], dtype=np.float32)) / ESCALAS
    diferencia = (interpolar_gfs(grilla, x) - base) / ESCALAS
    angulo = h[:, None] * np.float32(np.pi / 12)
    altitud = (grilla.dem.ravel() - 3500) / 1500
    rasgos = np.broadcast_arrays(np.cos(angulo), np.sin(angulo), altitud,
                                np.hypot(pronostico[..., 2], pronostico[..., 3]))
    return np.concatenate((pronostico, diferencia, np.stack(rasgos, axis=-1)), axis=-1)


def variantes_residuales(historia, rasgos, base):
    x, error = map(np.concatenate, zip(*historia))
    media, desviacion = x.mean(0), x.std(0).clip(.01)
    i, j = np.triu_indices(x.shape[-1])

    def transformar(a, grado):
        b = ((a - media) / desviacion).clip(-5, 5)
        partes = [np.ones_like(b[..., :1]), b]
        if grado == 2:
            partes.append(b[..., i] * b[..., j])
        return np.concatenate(partes, axis=-1)

    for grado in (1, 2):
        f, mapas = transformar(x, grado), transformar(rasgos, grado)
        gram, prod = f.T @ f, f.T @ error
        penalizacion = np.eye(len(gram), dtype=gram.dtype) * len(f)
        for lam in (.05, .25):
            coeficientes = np.linalg.solve(gram + penalizacion * lam, prod)
            desvio = mapas @ coeficientes * ESCALAS
            for peso in (.125, .25, .5):
                p = base + peso * desvio
                p[..., 0] = p[..., 0].clip(0, 100)
                yield grado, lam, peso, p


def ejecutar(datos, destino):
    g, _, _, t, _, x, h, y = cargar(datos)
    destino.mkdir(parents=True, exist_ok=True)
    cortes = []
    resultados = []
    diagnosticos = []
    residuales = []
    historia = HistorialEnlazado()
    rng = np.random.default_rng(431)
    rng_residuales = np.random.default_rng(98)
    for corte in VENTANAS:
        fin = CORTES[CORTES.index(corte) + 1]
        idx = np.flatnonzero((t >= corte) & (t < fin))
        base, expertos = obtener_mapas(datos, destino, corte)
        f = atributos(g, x[idx], h[idx])
        dif = expertos - base[..., None]
        fase = h[idx] % 3 == 0
        objetivos = y[idx]
        base_fase, wrf_fase = base[fase], objetivos[fase]
        rasgos = rasgos_residuales(g, x[idx[fase]], h[idx[fase]], base_fase)
        diagnosticos.append(dict(corte=corte, extremos=extremos(base_fase, wrf_fase)))
        if len(cortes) >= 2:
            datos_ajuste = tuple(np.concatenate(a) for a in zip(*cortes))
            ent = t < corte
            clima = np.stack([y[ent & (h == hora)].mean(0) for hora in range(24)])[h[idx]]
            control = fase & (t[idx] >= f"{corte[:6]}2300")
            tramos = (("horario CSV", fase), ("control", control), ("todas las horas", slice(None)))
            referencias = [(nombre, m, *metricas(base[m], objetivos[m], clima[m]))
                           for nombre, m in tramos if not isinstance(m, np.ndarray) or m.any()]
            for limite, lam in ((.1, .002), (.1, .015), (.2, .002), (.2, .015), (.35, .002), (.35, .015)):
                p = base.copy()
                arboles = []
                for k, escala in enumerate((10., 1., 2., 2.)):
                    fa, da, ea = datos_ajuste
                    arbol = ajustar_arbol(fa, da[:, k] / escala, ea[:, k] / escala, limite, lam)
                    p[..., k] += arbol.aplicar(f, dif[..., k, :])
                    c, q, a, w, b, z = arbol.serializar()
                    arboles.append((VARIABLES[int(c)] if c >= 0 else "sin división",
                                    float(q), int(a), float(w), int(b), float(z)))
                p[..., 0] = p[..., 0].clip(0, 100)
                for nombre, m, ref, rmse_base in referencias:
                    score, rmse = metricas(p[m], objetivos[m], clima[m])
                    resultados.append(dict(corte=corte, tramo=nombre, peso_maximo=limite, penalizacion=lam,
                                           v10=ref, moe=score, rmse_v10=rmse_base, rmse=rmse, selectores=arboles))
            tramos_residuales = [("horario CSV", slice(None))]
            if control.any():
                tramos_residuales.append(("control", control[fase]))
            clima_fase = clima[fase]
            referencias_fase = [(nombre, sel, metricas(base_fase[sel], wrf_fase[sel], clima_fase[sel])[0])
                                for nombre, sel in tramos_residuales]
            for grado, lam, peso, p in variantes_residuales(historia.snapshot(), rasgos, base_fase):
                for nombre, sel, ref in referencias_fase:
                    score, rmse = metricas(p[sel], wrf_fase[sel], clima_fase[sel])
                    residuales.append(dict(corte=corte, tramo=nombre, grado=grado, penalizacion=lam,
                                           peso=peso, v10=ref, residual=score, rmse=rmse))
        puntos = rng.choice(g.dem.size, 40, replace=False)
        cortes.append((f[:, puntos].reshape(-1, 5), dif[:, puntos].reshape(-1, 4, 3),
                       (y[idx][:, puntos] - base[:, puntos]).reshape(-1, 4)))
        puntos = rng_residuales.choice(g.dem.size, 96, replace=False)
        historia.append((rasgos[:, puntos].reshape(-1, rasgos.shape[-1]),
                         ((wrf_fase[:, puntos] - base_fase[:, puntos]) / ESCALAS).reshape(-1, 4)))
        print(f"{corte} | {len(idx)} horas | {len(cortes) - 1} ventanas previas", flush=True)
    (destino / "resultados.json").write_text(json.dumps(resultados, indent=2), encoding="utf-8")
    (destino / "extremos.json").write_text(json.dumps(diagnosticos, indent=2), encoding="utf-8")
    (destino / "residuales.json").write_text(json.dumps(residuales, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datos", type=Path, default=ROOT / "data")
    p.add_argument("--destino", type=Path, default=ROOT / "salidas" / "experimentos_moe")
    args = p.parse_args()
    ejecutar(args.datos, args.destino)
