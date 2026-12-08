from unittest import TestCase

import numpy as np

from train import diagnosticar_humedad_v18 as dh
from train import experimento_v18_bagging as v18


class TestDiagnosticoHumedadV18(TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.v11 = rng.uniform(20, 90, (4, 6, 4)).astype(np.float32)
        self.ramas = {r: self.v11 + rng.normal(0, 3, self.v11.shape).astype(np.float32) for r in v18.PESOS}

    def test_mezcla_sin_escala_reproduce_v18(self):
        np.testing.assert_allclose(dh.mezcla(self.v11, self.ramas), v18.mezclar_v14(self.v11, self.ramas), atol=1e-5)

    def test_con_mezcla_conserva_correccion_y_hora_cero(self):
        cero = np.array([True, False, False, False])
        p18 = dh.mezcla(self.v11, self.ramas) + 1.0
        p18[cero] = 42.0
        correccion = np.ones_like(p18)
        correccion[cero] = 0.0
        c = dict(bloque=dict(v11=self.v11), cero=cero, p18=p18, correccion=correccion)
        pred = dh.con_mezcla(c, self.ramas)
        np.testing.assert_array_equal(pred[cero], p18[cero])
        np.testing.assert_allclose(pred[~cero][..., 1:], p18[~cero][..., 1:], atol=1e-4)

    def test_previas_son_causales(self):
        for clave, previas in dh.PREVIAS.items():
            self.assertTrue(all(q[:10] < clave[:10] for q in previas), clave)
