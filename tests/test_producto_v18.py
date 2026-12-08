import unittest

import numpy as np

from app.modelo import ROOT, horas_utc, ventanas
from app.modelo_v17 import (
    CORRECCION_V17, ESTADOS_V18, ESTATICOS, PESOS_V10, PESOS_V11, PESOS_V14,
    VERIFICACION_V18, ModeloV17, predecir_m1_numpy,
)

TEST = ROOT / "data" / "test.npz"
ARTEFACTOS = (
    PESOS_V14, PESOS_V11, PESOS_V10, CORRECCION_V17, ESTATICOS, TEST,
    VERIFICACION_V18, *ESTADOS_V18,
)


@unittest.skipUnless(all(ruta.is_file() for ruta in ARTEFACTOS), "Faltan artefactos locales de V18.")
class ProductoV18(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modelo = ModeloV17(estados_v18=ESTADOS_V18)
        with np.load(TEST, allow_pickle=False) as archivo:
            cls.tiempos = archivo["times"][:3]
            cls.x = ventanas(archivo["X"][:3], cls.tiempos)

    def test_v18_difiere_de_v17_en_h0_y_en_las_demas_horas(self):
        v17 = ModeloV17()
        self.assertEqual(self.modelo.version, "v18")
        self.assertNotEqual(self.modelo.id_modelo, v17.id_modelo)
        h0 = horas_utc(self.tiempos) == 0
        self.assertTrue(h0.any() and (~h0).any())
        actual = self.modelo.predecir(self.x, self.tiempos)
        anterior = v17.predecir(self.x, self.tiempos)
        self.assertTrue(np.any(actual[h0] != anterior[h0]))
        self.assertTrue(np.any(actual[~h0] != anterior[~h0]))

    def test_media_de_semillas_coincide_con_la_exportacion(self):
        from train.experimento_v18_bagging import PREDICTORES, media_semillas, mezclar_v14

        g = self.modelo.grilla
        estado = self.modelo.estado_v14
        h = horas_utc(self.tiempos)
        ramas = {}
        for rama, predictor in PREDICTORES.items():
            extras = []
            for ruta in ESTADOS_V18:
                if ruta.stem.startswith(f"{rama}-"):
                    with np.load(ruta, allow_pickle=False) as archivo:
                        extra = {k: archivo[k] for k in archivo.files if k not in ("firma", "segundos")}
                    extras.append(predictor(g, estado | extra, self.x, h))
            ramas[rama] = media_semillas(predictor(g, estado, self.x, h), extras)
        ramas["m1"] = predecir_m1_numpy(g, estado, self.x, h)
        base_v11 = self.modelo.v11.predecir(self.x, self.tiempos)
        base, u5 = self.modelo.predecir_v14(self.x, self.tiempos)
        self.assertEqual(u5.dtype, np.float32)
        np.testing.assert_array_equal(u5, ramas["u5"])
        np.testing.assert_array_equal(base, mezclar_v14(base_v11, ramas))
