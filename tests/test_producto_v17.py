import unittest

import numpy as np

from app.modelo import ROOT, ventanas
from app.modelo_v17 import (
    CORRECCION_V17, ESTATICOS, PESOS_V10, PESOS_V11, PESOS_V14, ModeloV17,
)

TEST = ROOT / "data" / "test.npz"
PLANTILLA = ROOT / "data" / "sample_submission.csv"
CSV = CORRECCION_V17.with_name("submission_v17.csv")
ARTEFACTOS = (PESOS_V14, PESOS_V11, PESOS_V10, CORRECCION_V17, ESTATICOS, TEST, PLANTILLA, CSV)


@unittest.skipUnless(all(ruta.is_file() for ruta in ARTEFACTOS), "Faltan artefactos locales de V17.")
class ParidadProductoV17(unittest.TestCase):
    def test_prediccion_del_visor_coincide_con_el_csv(self):
        modelo = ModeloV17()
        with np.load(TEST, allow_pickle=False) as archivo:
            tiempos = archivo["times"]
            mapas = modelo.predecir(ventanas(archivo["X"], tiempos), tiempos)

        dtype = [("id", "U32"), *[(canal, "f8") for canal in ("RH", "T", "U", "V")]]
        with CSV.open() as archivo:
            self.assertEqual(archivo.readline().strip(), "id,RH,T,U,V")
            csv = np.loadtxt(archivo, delimiter=",", dtype=dtype)
        ids = np.loadtxt(PLANTILLA, delimiter=",", usecols=0, dtype=str, skiprows=1)
        self.assertEqual(len(csv), 646_800)
        np.testing.assert_array_equal(csv["id"], ids)

        horas = {tiempo: i for i, tiempo in enumerate(tiempos)}
        indices = [(horas[t], int(fila), int(columna))
                   for t, fila, columna in (i.split("_") for i in ids)]
        hora, fila, columna = np.asarray(indices).T
        actual = mapas[hora, fila, columna].round(3)
        esperado = np.column_stack([csv[canal] for canal in ("RH", "T", "U", "V")])
        self.assertTrue(np.isfinite(mapas).all() and np.isfinite(esperado).all())
        # Compara en milésimas para evitar que el error binario alrededor de 0,001
        # cuente como diferencia adicional tras el redondeo del exportador.
        delta = np.abs(np.rint(actual.astype(np.float64) * 1000) - np.rint(esperado * 1000))
        maximo = delta.max(axis=0) / 1000
        self.assertLessEqual(maximo.max(), 1e-3, f"Máximos RH/T/U/V: {maximo}")
