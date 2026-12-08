import unittest

import numpy as np

from train.probar_moe import ajustar_arbol
from train.estructuras_aprendizaje import (
    ArbolBinarioExpertos,
    HistorialEnlazado,
    HojaExperto,
    NodoDecision,
)


class HistorialEnlazadoTest(unittest.TestCase):
    def test_snapshot_conserva_orden_y_no_cambia_con_nuevos_registros(self):
        historial = HistorialEnlazado()
        historial.append(("20240401", 1))
        vista = historial.snapshot()
        historial.append(("20240416", 2))

        self.assertEqual(vista, (("20240401", 1),))
        self.assertEqual(historial.snapshot(), (("20240401", 1), ("20240416", 2)))
        self.assertEqual(len(historial), 2)


class ArbolBinarioExpertosTest(unittest.TestCase):
    def test_ajuste_separa_expertos_por_regimen(self):
        caracteristicas = np.array([[0.0], [0.0], [1.0], [1.0]], dtype=np.float32)
        diferencias = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 2.0], [0.0, 2.0]], dtype=np.float32)
        errores = np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32)

        arbol = ajustar_arbol(caracteristicas, diferencias, errores, limite=0.75, lam=0.001)

        np.testing.assert_array_equal(arbol.serializar()[[0, 2, 4]], [0.0, 0.0, 1.0])
        np.testing.assert_allclose(arbol.aplicar(caracteristicas, diferencias), [0.75, 0.75, 1.5, 1.5])

    def test_selecciona_un_experto_distinto_en_cada_rama(self):
        arbol = ArbolBinarioExpertos(
            NodoDecision(
                caracteristica=0,
                umbral=0.5,
                izquierda=HojaExperto(experto=0, peso=0.25),
                derecha=HojaExperto(experto=1, peso=0.5),
            )
        )
        caracteristicas = np.array([[[0.2], [0.8]]], dtype=np.float32)
        diferencias = np.array([[[4.0, 10.0], [8.0, 6.0]]], dtype=np.float32)

        np.testing.assert_array_equal(arbol.aplicar(caracteristicas, diferencias), [[1.0, 3.0]])
        np.testing.assert_array_equal(arbol.serializar(), [0.0, 0.5, 0.0, 0.25, 1.0, 0.5])

    def test_hoja_unica_es_compatible_con_el_formato_legacy(self):
        arbol = ArbolBinarioExpertos(HojaExperto(experto=1, peso=0.2))
        diferencias = np.array([[2.0, 5.0], [3.0, 10.0]], dtype=np.float32)

        np.testing.assert_array_equal(arbol.aplicar(np.empty((2, 0)), diferencias), [1.0, 2.0])
        np.testing.assert_allclose(arbol.serializar(), [-1.0, 0.0, 1.0, 0.2, 1.0, 0.2])
        restaurado = ArbolBinarioExpertos.deserializar(arbol.serializar())
        np.testing.assert_array_equal(restaurado.aplicar(np.empty((2, 0)), diferencias), [1.0, 2.0])

    def test_serializacion_rechaza_formato_invalido(self):
        with self.assertRaises(ValueError):
            ArbolBinarioExpertos.deserializar(np.array([0.0, 0.5]))


if __name__ == "__main__":
    unittest.main()
