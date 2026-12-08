import unittest

import numpy as np
import torch

from train.entrenar_u5_vectorial import presion_vapor
from train.experimento_u5_vapor import solo_rh


class TestPresionVapor(unittest.TestCase):
    def test_valores_magnus(self):
        self.assertAlmostEqual(
            presion_vapor(torch.tensor(100.0), torch.tensor(273.15)).item(), 6.112, delta=1e-4,
        )
        self.assertAlmostEqual(
            presion_vapor(torch.tensor(50.0), torch.tensor(293.15)).item(), 11.6847, delta=1e-3,
        )

    def test_gradientes_finitos_en_recortes(self):
        for rh, t in ((0.0, 280.0), (50.0, 200.0), (50.0, 350.0)):
            rh_t = torch.tensor(rh, requires_grad=True)
            t_t = torch.tensor(t, requires_grad=True)
            presion_vapor(rh_t, t_t).backward()
            self.assertTrue(torch.isfinite(rh_t.grad).all())
            self.assertTrue(torch.isfinite(t_t.grad).all())


class TestSoloRh(unittest.TestCase):
    def test_cambia_solo_rh_sin_mutar(self):
        rng = np.random.default_rng(0)
        u5 = rng.random((2, 5, 4))
        variante = rng.random((2, 5, 4))
        original = u5.copy()
        salida = solo_rh(u5, variante)
        np.testing.assert_array_equal(salida[..., 0], variante[..., 0])
        np.testing.assert_array_equal(salida[..., 1:], u5[..., 1:])
        np.testing.assert_array_equal(u5, original)
        self.assertIsNot(salida, u5)


if __name__ == "__main__":
    unittest.main()
