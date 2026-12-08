import unittest

import numpy as np

from train.experimento_v20_mezcla import (
    K_GRID,
    PESO_RAMAS,
    aplicar,
    ajustar_causal,
    mezclar,
)


class V20MezclaTests(unittest.TestCase):
    def test_pesos_v14_suman_uno_por_canal(self):
        np.testing.assert_allclose(PESO_RAMAS.sum(axis=0), 1.0, atol=1e-12)

    def test_mezcla_y_shrink_respetan_grupo_horario(self):
        ramas = np.zeros((2, 1, 2, 4), dtype=np.float32)
        ramas[0, 0, 0] = [20, 270, 1, -1]
        ramas[0, 0, 1] = [40, 290, 3, 1]
        ramas[1, 0, 0] = [20, 270, 1, -1]
        ramas[1, 0, 1] = [40, 290, 3, 1]
        pesos = np.zeros((8, 4, 2), dtype=np.float64)
        pesos[0] = np.array([[1, 0], [1, 0], [1, 0], [1, 0]])
        pesos[1] = np.array([[0, 1], [0, 1], [0, 1], [0, 1]])
        clima = np.zeros((2, 1, 4), dtype=np.float32)
        out = aplicar(ramas, clima, np.array([2, 3]), pesos, np.full(4, 0.5))
        np.testing.assert_allclose(out[0, 0], ramas[0, 0, 0] * 0.5)
        np.testing.assert_allclose(out[1, 0], ramas[1, 0, 1] * 0.5)

    def test_ajuste_causal_devuelve_pesos_suma_uno_y_k_de_grid(self):
        rng = np.random.default_rng(3)
        horas = np.arange(24)
        clima = np.zeros((24, 3, 4), dtype=np.float32)
        ramas = rng.normal(size=(24, 3, len(PESO_RAMAS), 4)).astype(np.float32)
        w = PESO_RAMAS.astype(np.float32)
        objetivo = mezclar(ramas, w)
        bloque = {"ramas": ramas, "y": objetivo, "clima": clima, "horas": horas}
        pesos, ks = ajustar_causal([bloque], ridge=0.1)
        np.testing.assert_allclose(pesos.sum(axis=2), 1.0, atol=1e-9)
        self.assertTrue(np.isin(ks, K_GRID).all())
        self.assertEqual(pesos.shape, (8, 4, len(PESO_RAMAS)))


if __name__ == "__main__":
    unittest.main()
