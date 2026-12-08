import unittest

import torch

from train.entrenar_u5_vectorial import perdida_vectorial


class TestPerdidaVectorial(unittest.TestCase):
    def test_componentes_y_mascara(self):
        wrf = torch.tensor([[[[0.]], [[0.]], [[8.]], [[0.]]]])
        error_paralelo = torch.tensor([[[[0.]], [[0.]], [[2.]], [[0.]]]])
        error_perpendicular = torch.tensor([[[[0.]], [[0.]], [[0.]], [[2.]]]])
        viento_fuerte = torch.ones((1, 1, 1, 1))
        paralela = perdida_vectorial(wrf + error_paralelo, wrf, viento_fuerte, viento_fuerte, 1.0)
        perpendicular = perdida_vectorial(
            wrf + error_perpendicular, wrf, viento_fuerte, viento_fuerte, 1.0,
        )
        sin_viento_fuerte = perdida_vectorial(
            wrf + error_paralelo, wrf, torch.zeros_like(viento_fuerte), viento_fuerte, 1.0,
        )
        self.assertAlmostEqual(paralela.item() / perpendicular.item(), 6.0, places=5)
        self.assertEqual(sin_viento_fuerte.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
