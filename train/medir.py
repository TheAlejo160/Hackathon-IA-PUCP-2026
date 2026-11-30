import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from app.modelo import Modelo, PESOS, ROOT, ventanas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mide un lote de 24 mapas completos")
    parser.add_argument("--mlx", action="store_true", help="compara también con MLX")
    parser.add_argument("--pesos", type=Path, default=PESOS)
    args = parser.parse_args()

    with np.load(ROOT / "data" / "test.npz", allow_pickle=False) as f:
        x, tiempos = f["X"][:26], f["times"][:26]
    x, tiempos = ventanas(x, tiempos)[2:], tiempos[2:]
    salidas = {}
    for motor in (("numpy", "mlx") if args.mlx else ("numpy",)):
        modelo = Modelo(ruta=args.pesos, motor=motor)
        mediciones = []
        for i in range(13):
            inicio = perf_counter()
            salidas[motor] = modelo.predecir(x, tiempos)
            mediciones.append((perf_counter() - inicio) * 1000)
        print(f"{motor}: primera {mediciones[0]:.2f} ms | mediana {median(mediciones[1:]):.2f} ms")
    if args.mlx:
        np.testing.assert_allclose(salidas["mlx"], salidas["numpy"], atol=0.0001, rtol=0)
        print(f"Diferencia absoluta máxima: {np.max(np.abs(salidas['mlx'] - salidas['numpy'])):.7f}")
