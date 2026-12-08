"""Compara RFF de residuos causales V14 contra V14 y V17, sin GPU."""
import argparse
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np

from app.modelo import ROOT
from train.experimento_v14 import cargar_bloques_hasta_v13
from train.experimento_v15 import prediccion_v14
from train.experimento_v13 import diagnosticar_extremos, interpolar_paso
from train.experimento_v17 import (ALPHA_RFF, ESCALAS, PESO_H0, PESO_U5_H0,
    ajustar_h0, ajustar_rff, cargar_predicciones_v10, predecir_h0,
    predecir_rff, preparar_gfs, sha256)
from train.mejorar import metricas

ALPHAS = (0.25, 0.5)
DESARROLLO = ('2024050100', '2024051600', '2024060100')
BASE_SHA = '0a2176c8e7b83717b63d835720ee871304851388f4bbe1d257bac0a7a01cdcfe'


def indices_oof(tiempos, presentes, corte):
    """Solo mapas OOF con observaciones estrictamente anteriores al corte."""
    tiempos = np.asarray(tiempos)
    presentes = np.asarray(presentes, dtype=bool)
    if tiempos.shape != presentes.shape:
        raise ValueError('Las fechas y la máscara OOF no coinciden')
    return np.flatnonzero(presentes & (tiempos < corte))


def medir(pred, y, clima):
    score, _ = metricas(pred, y, clima)
    rmse = dict(zip(('RH', 'T', 'U', 'V'), map(float, np.sqrt(np.mean(np.square((pred - y).astype(np.float64)), axis=(0, 1))))))
    sesgo = np.mean(pred - y, axis=(0, 1), dtype=np.float64)
    return dict(skill=float(score), rmse=rmse,
                sesgo=dict(zip(('RH', 'T', 'U', 'V'), map(float, sesgo))),
                extremos=diagnosticar_extremos(pred, y))


def tramos(b):
    fase = b['horas'] % 3 == 0
    return [(n, m) for n, m in (('horario CSV', fase),
        ('control', fase & b['control']), ('todas las horas', np.ones(len(fase), bool))) if m.any()]


def ejecutar(datos, salida):
    inicio = perf_counter()
    raiz = ROOT / 'salidas'
    c12, c13, c14 = [raiz / f'experimentos_v{n}_mps/cache' for n in (12, 13, 14)]
    checkpoint = raiz / 'candidato_v14_mps/cordillera_v14.npz'
    digest = sha256(checkpoint)
    if digest != BASE_SHA:
        raise ValueError(f'Checkpoint V14 inesperado: {digest}')
    ref14 = json.loads((raiz / 'experimentos_v14_mps/resultados_v14_ensamble_12.json').read_text())['detalle']['U2+U3+U4+U5+M1_ch']
    ref17 = json.loads((raiz / 'experimentos_v17_mps/resultados_v17.json').read_text())['detalle']
    ref = lambda rows, b, tramo: next(f for f in rows if f['corte'] == b['corte'] and f['adicional'] == b['adicional'] and f['tramo'] == tramo)
    g, terreno, t, x, h, y, bloques = cargar_bloques_hasta_v13(datos, c12, c13, True)
    bloques = [b for b in bloques if b['evaluar']]
    # Check all reference skills before fitting any residual correction.
    max_error = 0.0
    for b in bloques:
        p, _ = prediccion_v14(b, c14)
        for nombre, m in tramos(b):
            score, _ = metricas(p[m], b['y'][m], b['clima'][m])
            max_error = max(max_error, abs(score - ref(ref14, b, nombre)['v14']))
    if max_error > 1e-5:
        raise ValueError(f'V14 no reproduce referencia: {max_error}')
    print(f'V14 referencia: error máximo {max_error:.9g}', flush=True)
    gfs, ns, ew = preparar_gfs(g, x)
    tendencia = gfs - interpolar_paso(g, x[:, 0])
    v10, expertos, presentes10 = cargar_predicciones_v10(t, y, c12)
    v14 = np.full_like(y, np.nan, dtype=np.float32)
    presentes14 = np.zeros(len(t), bool)
    filas, seleccion = [], None
    for b in bloques:
        corte, idx = b['corte'], b['idx']
        p14, _ = prediccion_v14(b, c14)
        v14[idx] = p14
        ent14 = indices_oof(t, presentes14, corte)
        # For application, V14 feature maps must exist for this block.
        if len(ent14):
            modelo = ajustar_rff(ent14, h, y, terreno, gfs, ns, ew, tendencia, v14, expertos)
            residual = predecir_rff(idx, h, terreno, gfs, ns, ew, tendencia, v14, expertos, modelo)
        else:
            residual = np.zeros_like(p14)
        ent10 = np.flatnonzero(presentes10 & (t < corte) & (h > 0))
        rff17 = ajustar_rff(ent10, h, y, terreno, gfs, ns, ew, tendencia, v10, expertos)
        h0 = ajustar_h0(np.flatnonzero((t < corte) & (h == 0)), h, y, gfs, ns, ew)
        sufijo = f'{corte}-adicional' if b['adicional'] else corte
        with np.load(c14 / f'unet-U5_geo-{sufijo}.npz', allow_pickle=False) as f:
            u5 = f['pred']
        p17 = p14.copy()
        cero = b['horas'] == 0
        p17[cero] = PESO_H0 * predecir_h0(idx[cero], gfs, ns, ew, h0) + PESO_U5_H0 * u5[cero]
        resto = ~cero
        r17 = predecir_rff(idx[resto], h, terreno, gfs, ns, ew, tendencia, v10, expertos, rff17)
        p17[resto] += ALPHA_RFF * np.clip(r17, -1.5 * ESCALAS, 1.5 * ESCALAS)
        p17[..., 0] = np.clip(p17[..., 0], 0, 100)
        if corte not in DESARROLLO and seleccion is None:
            # The same set of development slices is used for each configuration.
            seleccion = max(ALPHAS, key=lambda a: np.mean([f['candidatos'][str(a)]['skill'] for f in filas]))
            print(f'Configuración seleccionada en desarrollo: alpha={seleccion}', flush=True)
        alphas = ALPHAS if seleccion is None else (seleccion,)
        candidatos = {}
        for alpha in alphas:
            p = p14.copy()
            p[..., 2:] += alpha * np.clip(residual[..., 2:], -3, 3)
            candidatos[str(alpha)] = p
        for nombre, m in tramos(b):
            met14, met17 = medir(p14[m], b['y'][m], b['clima'][m]), medir(p17[m], b['y'][m], b['clima'][m])
            referencia17 = ref(ref17, b, nombre)['v17']
            fila = dict(corte=corte, adicional=b['adicional'], tramo=nombre,
                periodo='desarrollo' if corte in DESARROLLO else 'desarrollo reutilizado',
                horas_entrenamiento_oof=int(len(ent14)), v14=met14, v17=met17,
                v17_json_descartado_skill=referencia17,
                candidatos={a: medir(p[m], b['y'][m], b['clima'][m]) for a,p in candidatos.items()})
            filas.append(fila)
        if not b['adicional']:
            presentes14[idx] = True
        print(f'{corte}: {len(ent14)} horas OOF', flush=True)
    for f in filas:
        f['v19'] = f['candidatos'][str(seleccion)]
        f['delta_v14'] = f['v19']['skill'] - f['v14']['skill']
        f['delta_v17'] = f['v19']['skill'] - f['v17']['skill']
    aceptado = len(filas) == 12 and all(f['delta_v17'] > 0.0003 and all(
        f['v19']['rmse'][c] <= 1.005 * f['v14']['rmse'][c] for c in ('RH','T','U','V')) for f in filas)
    resultado = dict(metodo='RFF V17 ajustado sobre WRF−V14 OOF; corrección solo U/V',
        configuraciones=[dict(alpha=a) for a in ALPHAS], seleccion=seleccion,
        seleccion_criterio='mayor media de skill en tramos de desarrollo',
        base_v14_sha256=digest, dispositivo='cpu numpy', semilla_rff=77,
        git_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        archivos_sha256={str(p.relative_to(ROOT)): sha256(p) for p in [datos / 'train.npz', datos / 'static.npz',
            *sorted(c12.glob('*.npz')), *sorted(c13.glob('*.npz')), *sorted(c14.glob('*.npz'))]},
        rff_parametros=dict(componentes=384, puntos=100, ridge=0.05, limite_residuo_uv=3.0),
        referencia_v14_error_max=max_error, tolerancia=0.0003, limite_rmse_relativo=1.005,
        nota='Corte 23 junio se solapa con 16 junio; ninguno es holdout ciego. Primera ventana sin OOF V14. El JSON V17 indicado es la versión descartada 10/12; V17 se reconstruyó con el código actual Ridge+RFF.',
        resumen=dict(aceptado=aceptado, tramos=len(filas)), detalle=filas,
        duracion_s=perf_counter()-inicio)
    salida.mkdir(parents=True, exist_ok=True)
    ruta = salida / 'resultados_v19.json'
    ruta.write_text(json.dumps(resultado, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Gate: {aceptado} | {ruta}', flush=True)
    for f in filas:
        print(f"{f['corte']} {f['tramo']}: vs V14 {f['delta_v14']:+.7f}, vs V17 {f['delta_v17']:+.7f}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datos', type=Path, default=ROOT / 'data')
    parser.add_argument('--destino', type=Path, default=ROOT / 'salidas/experimentos_v19')
    args = parser.parse_args()
    ejecutar(args.datos, args.destino)
