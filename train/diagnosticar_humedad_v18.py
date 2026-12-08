"""Diagnóstico causal de humedad sobre V18 y pruebas posteriores sin reentrenar.

Reconstruye V17/V18 en los cinco cortes con los cachés V18 verificados y mide sobre las mismas
ventanas: sesgo y pendiente de RH, regímenes definidos solo con la predicción, curva de semillas,
escalas de mezcla, stacking causal, corrector por anomalía GFS y persistencia del sesgo por celda.
Ninguna prueba genera CSV. Uso: python -m train.diagnosticar_humedad_v18
"""
import argparse
import itertools
import subprocess
from pathlib import Path

import numpy as np

from train import experimento_v17 as v17
from train import experimento_v18_bagging as v18
from train.diagnosticar_v18 import corregir
from train.experimento_v14 import cargar_bloques_hasta_v13
from train.experimento_v18_adicional import rutas_adicional

S = v18.SALIDAS
EXPERIMENTOS = {
    "2024050100": S / "experimentos_v18_mayo01_mps", "2024051600": S / "experimentos_v18_mayo16_mps",
    "2024060100": S / "experimentos_v19_base_v18_mps", "2024061600": S / "experimentos_v19_base_v18_mps",
    "2024062300a": S / "experimentos_v18_junio23_mps",
}
CLAVES = tuple(EXPERIMENTOS)
PREVIAS = {"2024051600": CLAVES[:1], "2024060100": CLAVES[:2],
           "2024061600": CLAVES[:3], "2024062300a": CLAVES[:3]}
UNETS = ("u2", "u3", "u4", "u5")
DESTINO = S / "experimentos_v22_humedad" / "diagnostico_humedad_v18.json"


def mezcla(v11, ramas, escala=None):
    escala = escala or {}
    pred = v11.copy()
    for rama, peso in v18.PESOS.items():
        pred += escala.get(rama, 1.0) * peso * (ramas[rama] - v11)
    pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
    return pred


def reconstruir(datos):
    """Devuelve por corte: predicciones V17/V18, ramas promedio, semillas, WRF y máscaras."""
    g, terreno, t, x, h, y, bloques = cargar_bloques_hasta_v13(datos, *v18.CACHES[:2], True)
    gfs, ns, ew = v17.preparar_gfs(g, x)
    tendencia = gfs - v17.interpolar_paso(g, x[:, 0])
    v10, expertos, disponibles = v17.cargar_predicciones_v10(t, y, v18.CACHES[0])
    historico = v18._leer_json(v18.INFORME_V14)["detalle"][v18.PERFIL_V14]
    cortes = {}
    for bloque in bloques:
        corte, idx = bloque["corte"], bloque["idx"]
        clave = corte + ("a" if bloque["adicional"] else "")
        if clave not in EXPERIMENTOS or not bloque["evaluar"]:
            continue
        anteriores = t < corte
        n_ent = int(anteriores.sum())
        rutas = rutas_adicional() if bloque["adicional"] else v18._rutas_v14(v18.CACHES, corte)
        hist = {(f["corte"], f["tramo"]): f for f in historico if f["adicional"] == bloque["adicional"]}
        ramas, base, _ = v18._control_v14(bloque, rutas, n_ent, hist)
        semillas, promedio = {}, dict(ramas)
        for rama in UNETS:
            extra = []
            for ruta in sorted((EXPERIMENTOS[clave] / "cache").glob(f"{corte}-{rama}-*.npz")):
                with np.load(ruta, allow_pickle=False) as archivo:
                    extra.append(archivo["pred"])
            promedio[rama] = v18.media_semillas(ramas[rama], extra)
            semillas[rama] = [ramas[rama], *extra]
        rff_m = v17.ajustar_rff(np.flatnonzero(anteriores & disponibles & (h > 0)),
                                h, y, terreno, gfs, ns, ew, tendencia, v10, expertos)
        h0_m = v17.ajustar_h0(np.flatnonzero(anteriores), h, y, gfs, ns, ew)
        cero = h[idx] == 0
        h0 = v17.predecir_h0(idx[cero], gfs, ns, ew, h0_m)
        rff = v17.predecir_rff(idx[~cero], h, terreno, gfs, ns, ew, tendencia, v10, expertos, rff_m)
        p17 = corregir(base, ramas["u5"], cero, h0, rff)
        p18 = corregir(mezcla(bloque["v11"], promedio), promedio["u5"], cero, h0, rff)
        correccion = p18 - mezcla(bloque["v11"], promedio)
        correccion[cero] = 0.0
        cortes[clave] = dict(bloque=bloque, p17=p17, p18=p18, ramas=promedio, semillas=semillas,
                             cero=cero, correccion=correccion, wrf=bloque["y"], h0=h0, rff=rff,
                             n_ent=n_ent)
    return cortes, t, x, h, (g, terreno, y)


def con_mezcla(c, ramas, escala=None):
    """V18 con otra mezcla de ramas y la misma corrección V17 (00 UTC sin cambios)."""
    pred = mezcla(c["bloque"]["v11"], ramas, escala) + c["correccion"]
    pred[c["cero"]] = c["p18"][c["cero"]]
    pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
    return pred


def deltas(c, candidato):
    """Δskill y ΔRMSE relativo por canal frente a V18 en cada tramo oficial del corte."""
    filas = v18.evaluar_tramos(c["bloque"], c["p18"], candidato)
    return {f["tramo"]: dict(delta_skill=round(f["delta_skill"], 8),
                             delta_rmse_relativo={k: round(v, 6) for k, v in f["delta_rmse_relativo"].items()},
                             extremos=f["bagging"]["extremos"]) for f in filas}


def diagnostico_rh(c):
    p, w, clima = c["p18"][..., 0], c["wrf"][..., 0], c["bloque"]["clima"][..., 0]
    e = w - p
    pa = p - clima
    regimenes = {}
    for a, b in zip((0, 30, 50, 70, 85, 95), (30, 50, 70, 85, 95, 101)):
        m = (p >= a) & (p < b)
        regimenes[f"pred_RH_{a}_{b}"] = dict(fraccion=round(float(m.mean()), 4),
                                            sesgo_wrf_menos_pred=round(float(e[m].mean()), 3),
                                            rmse=round(float(np.sqrt((e[m] ** 2).mean())), 3))
    desacuerdo = np.stack([c["ramas"][r][..., 0] for r in (*UNETS, "m1")]).std(0)
    q50, q90 = np.quantile(desacuerdo, [0.5, 0.9])
    for nombre, m in (("desacuerdo_bajo", desacuerdo < q50), ("desacuerdo_alto", desacuerdo > q90)):
        regimenes[nombre] = dict(sesgo_wrf_menos_pred=round(float(e[m].mean()), 3),
                                 rmse=round(float(np.sqrt((e[m] ** 2).mean())), 3))
    return dict(sesgo=round(float(e.mean()), 3), rmse=round(float(np.sqrt((e ** 2).mean())), 3),
                pendiente_anomalia=round(float((pa * (w - clima)).sum() / (pa * pa).sum()), 4),
                regimenes=regimenes)


def curva_semillas(c):
    """Skill medio al promediar 1, 2 o 3 semillas en todas las U-Net."""
    medias = {}
    for n in (1, 2, 3):
        valores = []
        for comb in itertools.combinations(range(3), n):
            ramas = c["ramas"] | {r: np.mean([c["semillas"][r][i] for i in comb], 0) for r in UNETS}
            filas = v18.evaluar_tramos(c["bloque"], con_mezcla(c, ramas))
            valores.append([f["v14"]["skill"] for f in filas])
        medias[n] = np.mean(valores, 0)
    tramos = [f["tramo"] for f in v18.evaluar_tramos(c["bloque"], c["p18"])]
    return {tr: dict(ganancia_1_2=round(float(medias[2][i] - medias[1][i]), 6),
                     ganancia_2_3=round(float(medias[3][i] - medias[2][i]), 6))
            for i, tr in enumerate(tramos)}


def stacking_causal(cortes, lam=1.0):
    """Pesos por rama/canal con ridge hacia V18, ajustados solo con ventanas OOF previas."""
    w0 = np.stack([v18.PESOS[r] for r in v18.PESOS]).astype(np.float64)
    resultado = {}
    for clave, previas in PREVIAS.items():
        pesos = w0.copy()
        for ch in range(4):
            a_list, b_list = [], []
            for q in previas:
                c = cortes[q]; m = ~c["cero"]; v11 = c["bloque"]["v11"]
                a_list.append(np.stack([(c["ramas"][r][m, :, ch] - v11[m, :, ch]).ravel()[::5]
                                        for r in v18.PESOS], 1))
                b_list.append((c["wrf"][m, :, ch] - v11[m, :, ch] - c["correccion"][m, :, ch]).ravel()[::5])
            a, b = np.concatenate(a_list).astype(np.float64), np.concatenate(b_list).astype(np.float64)
            gram = a.T @ a / len(b) + lam * np.eye(len(w0))
            pesos[:, ch] = np.linalg.solve(gram, a.T @ b / len(b) + lam * w0[:, ch])
        c = cortes[clave]
        pred = c["bloque"]["v11"].copy()
        for i, r in enumerate(v18.PESOS):
            pred += pesos[i].astype(np.float32) * (c["ramas"][r] - c["bloque"]["v11"])
        pred += c["correccion"]
        pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
        pred[c["cero"]] = c["p18"][c["cero"]]
        resultado[clave] = deltas(c, pred)
    return resultado


def corrector_anomalia(cortes, t, x, ventana=240, lam=0.01):
    """RH += β·(anomalía de RH y T media GFS frente a las `ventana` horas previas)."""
    media = x[:, -1, ..., :2].mean((1, 2))  # hora t de la ventana t-2,t-1,t
    anom = np.array([media[i] - media[max(0, i - ventana):i].mean(0) if i else np.zeros(2)
                     for i in range(len(t))])
    resultado = {}
    for clave, previas in PREVIAS.items():
        f_list, e_list = [], []
        for q in previas:
            c = cortes[q]
            f_list.append(anom[c["bloque"]["idx"]]); e_list.append((c["wrf"] - c["p18"])[..., 0].mean(1))
        if clave.endswith("a"):  # horas 16–22 de junio del modelo causal del 16 de junio
            c = cortes["2024061600"]; k = t[c["bloque"]["idx"]] < "2024062300"
            f_list.append(anom[c["bloque"]["idx"]][k]); e_list.append((c["wrf"] - c["p18"])[..., 0].mean(1)[k])
        f, e = np.concatenate(f_list), np.concatenate(e_list)
        beta = np.linalg.solve(f.T @ f + lam * len(e) * np.diag(f.var(0)), f.T @ e)
        c = cortes[clave]
        pred = c["p18"].copy()
        pred[..., 0] = np.clip(pred[..., 0] + (anom[c["bloque"]["idx"]] @ beta)[:, None], 0.0, 100.0)
        resultado[clave] = dict(beta=[round(float(v), 4) for v in beta], tramos=deltas(c, pred))
    return resultado


def persistencia_celda(cortes):
    """Correlación del sesgo medio por celda entre ventanas consecutivas, por fuente."""
    claves = CLAVES[:4]
    salida = {}
    for fuente in ("v11", *UNETS, "m1", "p18"):
        sesgos = []
        for q in claves:
            c = cortes[q]
            pred = c["bloque"]["v11"] if fuente == "v11" else c["p18"] if fuente == "p18" else c["ramas"][fuente]
            sesgos.append((c["wrf"] - pred).mean(0))
        sesgos = np.array(sesgos)
        salida[fuente] = {canal: [round(float(np.corrcoef(sesgos[i, :, ch], sesgos[i + 1, :, ch])[0, 1]), 3)
                                  for i in range(3)] for ch, canal in enumerate(v18.VARIABLES)}
    return salida


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=v18.ROOT / "data")
    parser.add_argument("--salida", type=Path, default=DESTINO)
    args = parser.parse_args()
    cortes, t, x, _, _ = reconstruir(args.datos.resolve())
    control = {clave: {f["tramo"]: round(f["delta_skill"], 8)
                       for f in v18.evaluar_tramos(c["bloque"], c["p17"], c["p18"])}
               for clave, c in cortes.items()}
    escalas = {nombre: {clave: deltas(c, con_mezcla(c, c["ramas"], escala)) for clave, c in cortes.items()}
               for nombre, escala in (("unets_x1.25", dict.fromkeys(UNETS, 1.25)),
                                      ("u5_x1.25", {"u5": 1.25}), ("u5_x1.5", {"u5": 1.5}),
                                      ("sin_u2", {"u2": 0.0}))}
    informe = {
        "etapa": "desarrollo reutilizado; ninguna variante genera CSV",
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v18.ROOT, text=True).strip(),
        "control_v18_menos_v17": control,
        "rh_por_corte": {clave: diagnostico_rh(c) for clave, c in cortes.items()},
        "curva_semillas": {clave: curva_semillas(c) for clave, c in cortes.items()},
        "escalas_mezcla": escalas,
        "stacking_causal_lambda1": stacking_causal(cortes),
        "corrector_anomalia_gfs": corrector_anomalia(cortes, t, x),
        "persistencia_sesgo_celda": persistencia_celda(cortes),
    }
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    v18._guardar_json(args.salida, informe)
    print(f"Diagnóstico escrito en {args.salida}")


if __name__ == "__main__":
    main()
