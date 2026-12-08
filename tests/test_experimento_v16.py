import unittest

import numpy as np

from train.estructuras_aprendizaje import HistorialEnlazado
from train.experimento_v16 import ajustar, aplicar, rasgos_u, resumir


class ExperimentoV16Test(unittest.TestCase):
    def test_ajusta_el_residuo_por_celda_y_solo_cambia_u(self):
        base = np.zeros((4, 2, 4), dtype=np.float32)
        base[..., 2] = [1., 5.]
        horas = np.array([0, 6, 12, 18])
        clima = base[..., 2].copy()
        diferencias = np.zeros((4, 2, 5), dtype=np.float32)
        rasgos = rasgos_u(horas, base[..., 2], clima, diferencias)
        historia = HistorialEnlazado()
        historia.append(resumir(rasgos, np.broadcast_to([1., -1.], (4, 2))))
        coeficientes = ajustar(historia.snapshot())
        prediccion = aplicar(base, rasgos, coeficientes)

        np.testing.assert_allclose(prediccion[..., 2] - base[..., 2],
                                   np.broadcast_to(np.array([.12 * .2, -.12]) / 1.05, (4, 2)),
                                   atol=1.e-6)
        np.testing.assert_array_equal(prediccion[..., (0, 1, 3)], base[..., (0, 1, 3)])
        np.testing.assert_array_equal(base[..., 2], np.broadcast_to([1., 5.], (4, 2)))
