import copy
import unittest

import numpy as np
import torch

from train.experimento_u4_geografica import U4Geografica, mapa_sinoptico


class TestU4Geografica(unittest.TestCase):
    def test_rampa_geografica_y_gradiente(self):
        gfs_lats = np.array([4., 2., 0., -2., -4.])
        gfs_lons = np.array([-3., -1., 1., 3., 5.])
        wrf_lats = np.linspace(-3., 3., 9)
        wrf_lons = np.linspace(-2., 4., 9)
        mapa = mapa_sinoptico(gfs_lats, gfs_lons, wrf_lats, wrf_lons)
        modelo = U4Geografica(2, forma=(9, 9), base=8, mapa=mapa)
        campo = torch.tensor(gfs_lats[:, None] + 2 * gfs_lons[None, :], dtype=torch.float32)
        campo = campo[None, None].requires_grad_()
        esperado = (
            wrf_lats[:8].reshape(2, 4).mean(axis=1)[:, None]
            + 2 * wrf_lons[:8].reshape(2, 4).mean(axis=1)[None, :]
        )
        obtenido = copy.deepcopy(modelo).remuestrear(campo)
        np.testing.assert_allclose(obtenido.detach()[0, 0].numpy(), esperado, atol=1e-6)
        obtenido.sum().backward()
        self.assertAlmostEqual(campo.grad.sum().item(), 4)
        self.assertNotIn("indices_sinopticos", modelo.state_dict())


if __name__ == "__main__":
    unittest.main()
