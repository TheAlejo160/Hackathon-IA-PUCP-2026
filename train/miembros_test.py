"""Entrena un miembro con las 2 935 h oficiales y predice directamente las 792 h de test.

Los miembros de pérdida modificada (u5vect, u5vapor) no tienen entrenador "oficial" que guarde
estados; su entrenador causal acepta horas de validación sin etiqueta, así que se le pasan las
horas de test como validación y se ajusta con todas las horas de train (t < primera hora de test).
Mapas en `salidas/miembros_mps/test/{miembro}-{semilla}.npz`. El visor NumPy no los integra todavía.

    python -m train.miembros_test u5vect
"""
import argparse
import fcntl

import numpy as np
import torch

from app.modelo import horas_utc
from train import experimento_v18_bagging as v18
from train import exportar_v23
from train.calibrar_residuos import cargar
from train.cnn_regional import describir_relieve
from train.miembros import DESTINO, MIEMBROS


def mapas_test(nombre):
    """Media de las tres semillas finales de V18 para el miembro (792, celdas, 4)."""
    rama = MIEMBROS[nombre][0]
    rutas = [DESTINO / "test" / f"{nombre}-{s}.npz" for s in v18.semillas_rama(rama)]
    mapas = []
    for ruta in rutas:
        with np.load(ruta, allow_pickle=False) as a:
            mapas.append(a["pred"])
    return v18.media_semillas(mapas[0], mapas[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("miembro", choices=sorted(MIEMBROS))
    args = parser.parse_args()
    rama, entrenador = MIEMBROS[args.miembro]
    datos = (v18.ROOT / "data").resolve()
    (DESTINO / "test").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with (DESTINO / f".test-{args.miembro}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        g, _, _, t_ent, _, x_ent, h_ent, y_ent = cargar(datos)
        x_test, t_test = exportar_v23.cargar_test(datos)
        if len(t_ent) != 2935 or max(t_ent) >= min(t_test):
            raise ValueError("Se requieren las 2 935 h oficiales, todas previas a test.")
        x_all = np.concatenate((x_ent, x_test))
        t_all = np.concatenate((t_ent, t_test))
        h_all = np.concatenate((h_ent, horas_utc(t_test)))
        idx = np.arange(len(t_ent), len(t_all))
        entrada = g, describir_relieve(g), x_all, h_all, y_ent, t_all
        dispositivo = v18._mps()
        for s in v18.semillas_rama(rama):
            ruta = DESTINO / "test" / f"{args.miembro}-{s}.npz"
            if ruta.is_file():
                continue
            print(f"Entrenando {ruta.stem} con {len(t_ent)} h", flush=True)
            pred, costo = entrenador(*entrada, str(t_test[0]), idx, semilla=s, dispositivo=dispositivo)
            if costo["n_ent"] != 2935 or pred.shape != (792, y_ent.shape[1], 4) or not np.isfinite(pred).all():
                raise ValueError(f"Predicción de test inválida: {ruta.stem}")
            v18._guardar_npz(ruta, pred=pred, tiempos=t_test)
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
