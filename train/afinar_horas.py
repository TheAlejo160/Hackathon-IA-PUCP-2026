"""Entrena Cordillera v10 con afinidad horaria y confianza por historial."""
import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np

from app.modelo import ROOT, ventanas
from app.modelo_hibrido import (ModeloHibrido, afinidad_espacial, afinidad_horaria_selectiva,
                               distancia_normalizada, distancia_sector, interpolar_gfs)
from train.anclar import VENTANAS_VALIDACION, dias_antes, preparar_validacion
from train.aprender_afinidad import ajustar_especialista, base_espacial, entrenar as entrenar_v9
from train.calibrar_residuos import CORTES, cargar
from train.entrenar import exportar_csv
from train.mejorar import metricas
from train.sectorizar import FIN_OFICIAL

RANGO = 144
PESO = np.array([0., .025, 0., .05], dtype=np.float32)
CORTES_ADICIONALES = {"2024031800": "2024032100", "2024032600": "2024040100"}


def ajustar_horas(g, x, h, y, ent, dias, e):
    z = e["reg_referencias"]
    gf = interpolar_gfs(g, x[ent])
    desajuste = y[ent] - (gf - e["ancla_clima_gfs"][h[ent]])
    clima = np.stack([desajuste[(h[ent] == i) & (dias >= -35)].mean(0) for i in range(24)])
    objetivo = desajuste - clima[h[ent]]
    global_ = distancia_normalizada(z, z, e["reg_normas"], e["reg_escala_dist"])
    hrs = e["reg_horas_ref"]
    fase = afinidad_horaria_selectiva(hrs[:, None], hrs)
    penalizacion = .023 / np.exp(dias / 25).clip(.12)
    bases, coefs = [], []
    for j, canales in enumerate((slice(0, 2), slice(2, 4))):
        campos = objetivo[..., canales].reshape(len(ent), -1)
        base = base_espacial(campos, RANGO)
        reducido = campos @ base.T
        coeficientes = []
        for i, proy in enumerate(e["zona_proyecciones"][:, j]):
            local = z @ proy
            d = distancia_normalizada(local, local, np.sum(local ** 2, axis=1), e["zona_escalas"][i, j])
            k = afinidad_espacial(distancia_sector(global_, d, True)) * fase
            k.flat[::len(k) + 1] += penalizacion
            coeficientes.append(np.linalg.solve(k, reducido))
        # El ajuste conjunto conserva la covarianza de cada par. Solo se exporta T o V.
        bases.append(base[:, 1::2].copy())
        coefs.append(np.stack(coeficientes))
    confianza = np.float32(np.clip((len(ent) - 960) / 160, 0, 1))
    print(f"Experto horario | {len(ent)} horas | {RANGO} componentes por grupo | confianza {confianza:.3f}", flush=True)
    return dict(hora_base=np.stack(bases), hora_coeficientes=np.stack(coefs, axis=1),
                hora_clima=clima, hora_peso=PESO, hora_confianza=confianza)


def validar(datos, corte):
    g, t, x, h, y, ent, dias, clima, v7, ancla = preparar_validacion(datos, corte)
    v8 = v7 | ancla
    v9 = v8 | ajustar_especialista(g, x, h, y, ent, dias, v8)
    v10 = v9 | ajustar_horas(g, x, h, y, ent, dias, v9)
    fin = CORTES_ADICIONALES[corte] if corte in CORTES_ADICIONALES else CORTES[CORTES.index(corte) + 1]
    val = np.flatnonzero((t >= corte) & (t < fin))
    fase = h[val] % 3 == 0
    control = fase & (t[val] >= f"{corte[:6]}2300")
    for nombre, estado in (("v8", v8), ("v9", v9), ("v10", v10)):
        p = ModeloHibrido(g, estado, "numpy").predecir(x[val], t[val])
        for tramo, sel in (("horario Kaggle", fase), ("desde el día 23", control), ("todas las horas", slice(None))):
            if isinstance(sel, np.ndarray) and not sel.any():
                continue
            score, rmse = metricas(p[sel], y[val][sel], clima[h[val][sel]])
            print(f"{corte} | {tramo} | {nombre} | skill {score:.6f} | RMSE {rmse}", flush=True)


def entrenar(datos, destino):
    with tempfile.TemporaryDirectory() as temp:
        entrenar_v9(datos, Path(temp))
        with np.load(Path(temp) / "cordillera_v9.npz", allow_pickle=False) as f:
            estado = dict(f)
    g, _, _, t, _, x, h, y = cargar(datos)
    ent = np.flatnonzero(t < FIN_OFICIAL)
    estado.update(ajustar_horas(g, x, h, y, ent, dias_antes(t[ent], FIN_OFICIAL), estado))
    with np.load(datos / "test.npz", allow_pickle=False) as f:
        tiempos = f["times"]
        if min(tiempos) <= max(t):
            raise ValueError("Se solapan entrenamiento y prueba.")
        x_test = ventanas(f["X"], tiempos)
    pred = ModeloHibrido(g, estado, "numpy").predecir(x_test, tiempos)
    destino.mkdir(parents=True, exist_ok=True)
    pesos, csv = destino / "cordillera_v10.npz", destino / "submission_v10.csv"
    np.savez_compressed(pesos, **estado)
    exportar_csv(datos, csv, pred, tiempos, g.forma)
    for ruta in (pesos, csv):
        print(f"{ruta.name} | {ruta.stat().st_size:,} bytes | SHA-256 {hashlib.sha256(ruta.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=ROOT / "data")
    parser.add_argument("--destino", type=Path, default=ROOT / "salidas" / "candidato_v10")
    parser.add_argument("--validar", choices=tuple(CORTES_ADICIONALES) + VENTANAS_VALIDACION + ("2024040100",))
    args = parser.parse_args()
    if args.validar:
        validar(args.datos, args.validar)
    else:
        entrenar(args.datos, args.destino)
