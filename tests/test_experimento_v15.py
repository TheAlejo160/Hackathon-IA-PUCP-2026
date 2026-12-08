from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from train.estructuras_aprendizaje import HistorialEnlazado
from train.entrenar_v15 import verificar_paridad_csv_v14
from train.experimento_v15 import aplicar_expertos, aprobado, ajustar_expertos


class ExperimentoV15Test(unittest.TestCase):
    def test_entrena_con_historial_y_aplica_correccion_por_canal(self):
        historial = HistorialEnlazado()
        rasgos = np.arange(10, dtype=np.float32).reshape(5, 2)
        deltas = np.ones((5, 4, 5), dtype=np.float32)
        errores = np.ones((5, 4), dtype=np.float32)
        historial.append((rasgos, deltas, errores))

        arboles = ajustar_expertos(historial)
        base = np.zeros((2, 3, 4), dtype=np.float32)
        rasgos_test = np.ones((2, 3, 2), dtype=np.float32)
        deltas_test = np.ones((2, 3, 4, 5), dtype=np.float32)
        prediccion = aplicar_expertos(base, rasgos_test, deltas_test, arboles)

        self.assertEqual(len(arboles), 4)
        self.assertEqual(prediccion.shape, base.shape)
        self.assertTrue(np.isfinite(prediccion).all())
        self.assertTrue((prediccion[..., 0] <= 100).all())
        self.assertTrue((prediccion > base).all())

    def test_rechaza_ajuste_sin_registros_causales(self):
        with self.assertRaises(ValueError):
            ajustar_expertos(HistorialEnlazado())

    def test_exige_doce_tramos_distintos_con_control_adicional_y_sin_retrocesos(self):
        filas = [
            dict(corte=corte, tramo=tramo, adicional=corte == "2024062300", delta=0.)
            for corte, tramos in (
                ("2024050100", ("horario CSV", "todas las horas")),
                ("2024051600", ("horario CSV", "control", "todas las horas")),
                ("2024060100", ("horario CSV", "todas las horas")),
                ("2024061600", ("horario CSV", "control", "todas las horas")),
                ("2024062300", ("horario CSV", "todas las horas")),
            )
            for tramo in tramos
        ]
        self.assertFalse(aprobado(filas))
        filas[1]["delta"] = .001
        self.assertTrue(aprobado(filas))
        self.assertFalse(aprobado(filas[:-1] + filas[:1]))
        filas[-1]["delta"] = -.000001
        self.assertFalse(aprobado(filas))

    def test_comprueba_que_la_base_v14_reproduce_su_csv(self):
        with TemporaryDirectory() as temporal:
            datos = Path(temporal)
            ids = ["2024070100_0_0", "2024070100_0_1"]
            pd.DataFrame({"id": ids}).to_csv(datos / "sample_submission.csv", index=False)
            pd.DataFrame({
                "id": ids,
                "RH": [55.123, 56.988],
                "T": [260.002, 281.988],
                "U": [1.123, 2.988],
                "V": [3.123, 4.988],
            }).to_csv(datos / "submission_v14.csv", index=False)
            prediccion = np.array(
                [[[55.1234, 260.0014953613281, 1.1234, 3.1234], [56.9876, 281.9876, 2.9876, 4.9876]]],
                dtype=np.float32,
            )

            verificar_paridad_csv_v14(
                datos,
                datos / "submission_v14.csv",
                prediccion,
                np.array(["2024070100"]),
                (1, 2),
            )

            prediccion[0, 0, 0] += 0.01
            with self.assertRaises(ValueError):
                verificar_paridad_csv_v14(
                    datos,
                    datos / "submission_v14.csv",
                    prediccion,
                    np.array(["2024070100"]),
                    (1, 2),
                )


if __name__ == "__main__":
    unittest.main()
