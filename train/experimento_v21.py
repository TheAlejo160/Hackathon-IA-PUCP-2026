"""Ablaciones de signo meridional y recencia H0 frente a V17 reconstruido."""
import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
from datetime import timedelta

import numpy as np

from app.modelo import ROOT
from train import experimento_v17 as v17
from train.experimento_v14 import cargar_bloques_hasta_v13
from train.experimento_v15 import prediccion_v14
from train.experimento_v19_residuo import medir, tramos
from train.experimento_v13 import interpolar_paso

BASE_SHA = '0a2176c8e7b83717b63d835720ee871304851388f4bbe1d257bac0a7a01cdcfe'
VARIANTES = {'signo': (True, None), 'h0_30': (False, 30), 'h0_60': (False, 60),
             'signo_h0_30': (True, 30), 'signo_h0_60': (True, 60)}
CANALES = ('RH', 'T', 'U', 'V')


def preparar_gfs(grilla, x):
    gfs = interpolar_paso(grilla, x[:, 2])
    alrededor = v17.interpolar_alrededor(grilla, x[:, 2])
    return gfs, alrededor[0] - alrededor[1], alrededor[3] - alrededor[2]


def ajustar_h0(indices, h, y, gfs, ns, ew, tiempos, corte, tau):
    indices = indices[h[indices] == 0]
    if not len(indices) or tau <= 0:
        raise ValueError('Se requieren horas H0 anteriores y tau positivo')
    fechas = [datetime.strptime(str(tiempos[i]), '%Y%m%d%H') for i in indices]
    limite = datetime.strptime(str(corte), '%Y%m%d%H')
    edades = np.array([(limite - fecha).total_seconds() / 86400 for fecha in fechas])
    if np.any(edades <= 0):
        raise ValueError('El ajuste H0 debe preceder estrictamente al corte')
    pesos = np.exp(-edades / tau).astype(np.float32)
    rasgos, media, desviacion = v17.caracteristicas_h0(gfs[indices], ns[indices], ew[indices])
    xt = rasgos.transpose(1, 2, 0)
    objetivo = (y[indices] - gfs[indices]).transpose(1, 0, 2)
    penalizacion = np.eye(rasgos.shape[-1], dtype=np.float32) * v17.PESO_H0_RIDGE
    penalizacion[0, 0] = 1e-4
    gram = (xt * pesos) @ xt.swapaxes(1, 2) / pesos.sum() + penalizacion
    rhs = (xt * pesos) @ objetivo / pesos.sum()
    return media, desviacion, np.linalg.solve(gram, rhs).astype(np.float32)


def resumen(filas, nombre):
    ds = [f['variantes'][nombre]['delta'] for f in filas]
    guardrails = all(all(f['variantes'][nombre]['metricas']['rmse'][c] <= 1.005 * f['v17']['rmse'][c]
                         for c in CANALES) for f in filas)
    return dict(tramos=len(ds), ganados=sum(d > 0 for d in ds), delta_minimo=min(ds) if ds else None,
                delta_medio=float(np.mean(ds)) if ds else None, guardrails=guardrails,
                aceptado=len(ds) == 12 and all(np.isfinite(d) and d > 0.0003 for d in ds) and guardrails)


def ejecutar(datos, salida):
    inicio = perf_counter()
    raiz = ROOT / 'salidas'
    c12, c13, c14 = [raiz / f'experimentos_v{n}_mps/cache' for n in (12, 13, 14)]
    base14 = raiz / 'candidato_v14_mps/cordillera_v14.npz'
    base10 = ROOT / 'models/cordillera_v10.npz'
    if v17.sha256(base14) != BASE_SHA:
        raise ValueError('Hash V14 inesperado')
    salida.mkdir(parents=True, exist_ok=True)
    ruta = salida / 'resultados_v21.json'
    if ruta.exists():
        raise FileExistsError(ruta)
    g, terreno, t, x, h, y, bloques = cargar_bloques_hasta_v13(datos, c12, c13, True)
    gfs, ns, ew = preparar_gfs(g, x)
    tendencia = gfs - interpolar_paso(g, x[:, 0])
    v10, expertos, presentes = v17.cargar_predicciones_v10(t, y, c12)
    filas = []
    for b in (b for b in bloques if b['evaluar']):
        corte, idx = b['corte'], b['idx']
        p14, _ = prediccion_v14(b, c14)
        sufijo = f'{corte}-adicional' if b['adicional'] else corte
        with np.load(c14 / f'unet-U5_geo-{sufijo}.npz', allow_pickle=False) as archivo:
            u5 = archivo['pred']
        cero = b['horas'] == 0
        ent0 = np.flatnonzero((t < corte) & (h == 0))
        entr = np.flatnonzero(presentes & (t < corte) & (h > 0))
        # Dos RFF, uno con la orientación original y otro con la corregida.
        predicciones = {}
        for signo in (False, True):
            grad = ns if signo else -ns
            rff = v17.ajustar_rff(entr, h, y, terreno, gfs, grad, ew, tendencia, v10, expertos)
            residuo = v17.predecir_rff(idx[~cero], h, terreno, gfs, grad, ew, tendencia, v10, expertos, rff)
            for tau in (None, 30, 60):
                modelo = (v17.ajustar_h0(ent0, h, y, gfs, grad, ew) if tau is None else
                          ajustar_h0(ent0, h, y, gfs, grad, ew, t, corte, tau))
                pred = p14.copy()
                pred[cero] = v17.PESO_H0 * v17.predecir_h0(idx[cero], gfs, grad, ew, modelo) + v17.PESO_U5_H0 * u5[cero]
                pred[~cero] += v17.ALPHA_RFF * np.clip(residuo, -1.5 * v17.ESCALAS, 1.5 * v17.ESCALAS)
                pred[..., 0] = np.clip(pred[..., 0], 0, 100)
                predicciones[(signo, tau)] = pred
        for nombre, mask in tramos(b):
            base = medir(predicciones[(False, None)][mask], b['y'][mask], b['clima'][mask])
            resultados = {}
            for variante, cfg in VARIANTES.items():
                m = medir(predicciones[cfg][mask], b['y'][mask], b['clima'][mask])
                resultados[variante] = dict(metricas=m, delta=m['skill'] - base['skill'])
            filas.append(dict(corte=corte, adicional=b['adicional'], tramo=nombre,
                              periodo='desarrollo reutilizado', v17=base, variantes=resultados))
        print(f'{corte}: {len(filas)} tramos', flush=True)
    informe = dict(base_v14_sha256=BASE_SHA, base_v10_sha256=v17.sha256(base10),
        git_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        dispositivo='CPU NumPy', semilla_rff=v17.SEMILLA_RFF, epsilon=0.0003, limite_rmse_relativo=1.005,
        configuraciones=VARIANTES, nota='Desarrollo reutilizado; 23 junio se solapa con 16 junio; no hay holdout independiente.',
        archivos_sha256={str(p.relative_to(ROOT)): v17.sha256(p) for p in [datos / 'train.npz', datos / 'static.npz',
            *sorted(c12.glob('*.npz')), *sorted(c13.glob('*.npz')), *sorted(c14.glob('*.npz'))]},
        resumen={nombre: resumen(filas, nombre) for nombre in VARIANTES}, detalle=filas,
        duracion_s=perf_counter()-inicio)
    ruta.write_text(json.dumps(informe, indent=2, allow_nan=False), encoding='utf-8')
    for nombre, resultado in informe['resumen'].items():
        print(nombre, resultado, flush=True)



def exportar(datos, experimento, destino):
    from app.calibracion import describir_relieve
    from train.entrenar import exportar_csv
    from train.entrenar_v13 import verificar_csv
    from train.entrenar_v14 import predecir_u5_numpy
    from train.entrenar_v15 import inferir_v14, verificar_paridad_csv_v14

    informe = json.loads((experimento / 'resultados_v21.json').read_text(encoding='utf-8'))
    raiz = ROOT / 'salidas'
    c12, c13 = [raiz / f'experimentos_v{n}_mps/cache' for n in (12, 13)]
    base14 = raiz / 'candidato_v14_mps/cordillera_v14.npz'
    base10 = ROOT / 'models/cordillera_v10.npz'
    if v17.sha256(base14) != BASE_SHA or informe['base_v14_sha256'] != BASE_SHA or v17.sha256(base10) != informe['base_v10_sha256']:
        raise ValueError('Los checkpoints no coinciden con el backtest')
    for ruta, digest in informe['archivos_sha256'].items():
        if v17.sha256(ROOT / ruta) != digest:
            raise ValueError(f'Archivo de backtest modificado: {ruta}')
    detalle = informe['detalle']
    aprobadas = [nombre for nombre in VARIANTES if resumen(detalle, nombre)['aceptado']]
    if not aprobadas:
        raise ValueError('Ninguna variante cumple el gate de desarrollo')
    nombre = max(aprobadas, key=lambda n: resumen(detalle, n)['delta_medio'])
    signo, tau = VARIANTES[nombre]
    g, terreno, t, x, h, y, _ = cargar_bloques_hasta_v13(datos, c12, c13, True)
    gfs, ns, ew = preparar_gfs(g, x)
    if not signo:
        ns = -ns
    tendencia = gfs - interpolar_paso(g, x[:, 0])
    v10, expertos, presentes = v17.cargar_predicciones_v10(t, y, c12)
    ent0 = np.flatnonzero(h == 0)
    corte = (datetime.strptime(str(max(t)), '%Y%m%d%H') + timedelta(hours=1)).strftime('%Y%m%d%H')
    h0 = (v17.ajustar_h0(ent0, h, y, gfs, ns, ew) if tau is None else
          ajustar_h0(ent0, h, y, gfs, ns, ew, t, corte, tau))
    rff = v17.ajustar_rff(np.flatnonzero(presentes & (h > 0)), h, y, terreno, gfs, ns, ew, tendencia, v10, expertos)
    del g, terreno, t, x, h, y, gfs, ns, ew, tendencia, v10, expertos, presentes
    grilla, x, h, tiempos, base, _ = inferir_v14(datos, ROOT / 'models/cordillera_v11.npz', base14)
    verificar_paridad_csv_v14(datos, base14.parent / 'submission_v14.csv', base, tiempos, grilla.forma)
    with np.load(base14, allow_pickle=False) as f:
        u5 = predecir_u5_numpy(grilla, dict(f), x, h)
    with np.load(base10, allow_pickle=False) as f:
        v10, expertos = v17._predecir_expertos_v10(grilla, dict(f), x, h, tiempos)
    gfs, ns, ew = preparar_gfs(grilla, x)
    if not signo:
        ns = -ns
    tendencia = gfs - interpolar_paso(grilla, x[:, 0])
    cero = h == 0
    base[cero] = v17.PESO_H0 * v17.predecir_h0(np.flatnonzero(cero), gfs, ns, ew, h0) + v17.PESO_U5_H0 * u5[cero]
    residual = v17.predecir_rff(np.flatnonzero(~cero), h, describir_relieve(grilla), gfs, ns, ew, tendencia, v10, expertos, rff)
    base[~cero] += v17.ALPHA_RFF * np.clip(residual, -1.5 * v17.ESCALAS, 1.5 * v17.ESCALAS)
    base[..., 0] = np.clip(base[..., 0], 0, 100)
    destino.mkdir(parents=True, exist_ok=True)
    finales = [destino / n for n in ('submission_v21.csv', 'correccion_v21.npz', 'verificacion_v21.json')]
    if any(p.exists() for p in finales):
        raise FileExistsError('El destino contiene artefactos V21')
    with TemporaryDirectory(prefix='.v21-', dir=destino) as tmp:
        tmp = Path(tmp)
        csv, estado, verificacion = [tmp / p.name for p in finales]
        np.savez_compressed(estado, **dict(zip(('h0_media', 'h0_desviacion', 'h0_coeficientes',
            'rff_media', 'rff_desviacion', 'rff_proyeccion', 'rff_coeficientes'), (*h0, *rff))),
            variante=np.array(nombre), base_v14_sha256=np.array(BASE_SHA), base_v10_sha256=np.array(v17.sha256(base10)))
        exportar_csv(datos, csv, base, tiempos, grilla.forma)
        control = dict(variante=nombre, base_v14_sha256=BASE_SHA, base_v10_sha256=v17.sha256(base10),
                       correccion_sha256=v17.sha256(estado), submission_sha256=v17.sha256(csv),
                       verificacion_csv=verificar_csv(datos, csv))
        verificacion.write_text(json.dumps(control, indent=2, allow_nan=False), encoding='utf-8')
        for origen, final in zip((csv, estado, verificacion), finales):
            origen.replace(final)
    print(f"{finales[0]} | SHA-256 {control['submission_sha256']}", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datos', type=Path, default=ROOT / 'data')
    parser.add_argument('--destino', type=Path, default=ROOT / 'salidas/experimentos_v21')
    parser.add_argument('--exportar', action='store_true')
    args = parser.parse_args()
    if args.exportar:
        exportar(args.datos, args.destino, ROOT / 'salidas/candidato_v21')
        return
    ejecutar(args.datos, args.destino)


if __name__ == '__main__':
    main()
