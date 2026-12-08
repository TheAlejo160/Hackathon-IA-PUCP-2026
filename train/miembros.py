"""Registro de miembros para el apilado causal: entrena (o reutiliza) mapas por bloque y semilla.

Cada miembro reemplaza una rama de V18 (u4 o u5) y se entrena con las tres semillas de V18 en
los siete bloques del apilado (1 y 16 abr, 1 y 16 may, 1 y 16 jun, 23 jun). Los mapas quedan en
`salidas/miembros_mps/cache/{bloque}-{miembro}-{semilla}.npz` y el combinador los usa sin entrenar.

    python -m train.miembros u5vect --bloques dev      # 1 may–23 jun
    python -m train.miembros u5vect --bloques abril    # 1 y 16 abr
"""
import argparse
import fcntl
from functools import partial
from unittest.mock import patch

import numpy as np
import torch

from train import experimento_v18_bagging as v18
from train import experimento_v23 as v23
from train.diagnosticar_humedad_v18 import reconstruir
from train.entrenar_u5_vectorial import entrenar_u5_vectorial
from train.experimento_v14 import cargar_bloques_hasta_v13

DESTINO = v18.SALIDAS / "miembros_mps"
# miembro: (rama de V18 que reemplaza, entrenador). U4geo/U5ancha viven en las cachés de V23/V25.
MIEMBROS = {"u5vect": ("u5", entrenar_u5_vectorial),
            "u5vapor": ("u5", partial(entrenar_u5_vectorial, peso_vapor=0.25))}
ABRIL = ("2024040100", "2024041600")


def entrenar_dev(nombre, datos):
    rama, entrenador = MIEMBROS[nombre]
    cortes, t, x, h, (g, terreno, y) = reconstruir(datos)
    costos, dispositivo = {}, v18._mps()
    for clave, c in cortes.items():
        idx, n_ent = c["bloque"]["idx"], c["n_ent"]
        entrada = g, terreno, x, h, y[:n_ent], t
        for s in v23.semillas_v18(clave, rama):
            if (DESTINO / "cache" / f"{clave}-{nombre}-{s}.npz").is_file():
                continue  # mapa ya registrado (p. ej. copiado de un piloto con el mismo entrenador)
            v23.obtener(clave, nombre, s, entrenador, entrada, idx, n_ent, dispositivo, costos)


def entrenar_abril(nombre, datos):
    rama, entrenador = MIEMBROS[nombre]
    g, terreno, t, x, h, y, bloques = cargar_bloques_hasta_v13(datos, *v18.CACHES[:2], False)
    costos, dispositivo = {}, v18._mps()
    for corte in ABRIL:
        bloque = next(b for b in bloques if b["corte"] == corte)
        idx, n_ent = bloque["idx"], int(np.searchsorted(t, corte))
        entrada = g, terreno, x, h, y[:n_ent], t
        for s in v18.semillas_rama(rama, corte):
            if (DESTINO / "cache" / f"{corte}i-{nombre}-{s}.npz").is_file():
                continue
            v23.obtener(corte + "i", nombre, s, entrenador, entrada, idx, n_ent, dispositivo, costos)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("miembro", choices=sorted(MIEMBROS))
    parser.add_argument("--bloques", choices=("dev", "abril"), required=True)
    args = parser.parse_args()
    (DESTINO / "cache").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with (DESTINO / f".{args.miembro}-{args.bloques}.lock").open("w") as lock, \
            patch.object(v23, "DESTINO", DESTINO):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        datos = v18.ROOT / "data"
        (entrenar_dev if args.bloques == "dev" else entrenar_abril)(args.miembro, datos)


if __name__ == "__main__":
    main()
