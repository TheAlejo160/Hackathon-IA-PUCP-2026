import inspect
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from train import experimento_v18_bagging as v18


class TestBaggingV18(TestCase):
    def test_promedio_de_tres_semillas_y_mezcla_fija(self):
        v11 = np.array([[[50, 280, 2, -3]]], dtype=np.float32)
        ramas = {nombre: v11.copy() for nombre in v18.PESOS}
        base_u5 = v11 + np.array([0, 0, 3, -3], dtype=np.float32)
        ramas["u5"] = v18.media_semillas(base_u5, (base_u5 + 3, base_u5 + 6))
        np.testing.assert_array_equal(ramas["u5"], base_u5 + 3)
        with self.assertRaisesRegex(ValueError, "dos semillas"):
            v18.media_semillas(base_u5, (base_u5 + 3,))
        np.testing.assert_allclose(
            v18.mezclar_v14(v11, ramas), v11 + v18.PESO_V14_U5 * (base_u5 + 3 - v11),
        )
        np.testing.assert_array_equal(v11, [[[50, 280, 2, -3]]])

    def test_metricas_por_regimen_horario_y_canal(self):
        wrf = np.array([
            [[29, 280, 8, 0]], [[55, 285, 1, 0]], [[90, 282, 0, 8]],
        ], dtype=np.float32)
        bloque = {
            "corte": v18.CORTES[0], "horas": np.array([0, 1, 3]),
            "control": np.array([False, True, True]), "y": wrf, "clima": wrf + 4,
        }
        csv, control, todas = v18.evaluar_tramos(bloque, wrf + 2, wrf - 1)
        self.assertEqual([f["horas"] for f in (csv, control, todas)], [2, 1, 3])
        self.assertEqual(csv["v14"]["skill"], 0.5)
        self.assertEqual(csv["delta_skill"], 0.25)
        self.assertTrue(all(sesgo == -1 for sesgo in csv["bagging"]["sesgo"].values()))
        extremos = csv["bagging"]["extremos"]
        self.assertEqual(extremos["RH_seca"]["n"], 1)
        self.assertEqual(extremos["RH_saturada"]["n"], 1)
        self.assertEqual(extremos["U_viento_intenso"]["n"], 2)
        self.assertEqual(extremos["V_viento_intenso"]["rmse"], 1.0)

    def test_gate_exige_cada_tramo_y_todos_los_canales(self):
        cortes = v18.CORTES[:1]
        filas = [{
            "corte": cortes[0], "tramo": tramo, "delta_skill": 0.0006,
            "delta_rmse_relativo": dict(RH=0, T=0, U=-0.001, V=0.005),
        } for tramo in v18.TRAMOS]
        self.assertTrue(v18.aprobar(filas, cortes))
        self.assertFalse(v18.aprobar(filas[:-1], cortes))
        self.assertFalse(v18.aprobar(filas + filas[:1], cortes))
        self.assertFalse(v18.aprobar(filas, v18.CORTES))
        secundarias = [dict(filas[0], corte=v18.CORTES[1], tramo=tramo)
                       for tramo in ("horario CSV", "todas las horas")]
        self.assertTrue(v18.aprobar(filas + secundarias, v18.CORTES))
        filas[0]["delta_rmse_relativo"]["V"] = 0.00501
        self.assertFalse(v18.aprobar(filas, cortes))
        filas[0]["delta_rmse_relativo"]["V"] = 0.005
        filas[1]["delta_skill"] = v18.DELTA_MINIMO
        self.assertFalse(v18.aprobar(filas, cortes))
        filas[1]["delta_skill"] = None
        self.assertFalse(v18.aprobar(filas, cortes))

    def test_semillas_causales_y_defaults_oficiales(self):
        originales = dict(u2=1596, u3=1696, u4=1816, u5=2046)
        for rama, entrenador in v18.ENTRENADORES_FINALES.items():
            default = inspect.signature(entrenador).parameters["semilla"].default
            self.assertEqual(v18.semillas_rama(rama), (default, default + 10000, default + 20000))
            self.assertEqual(v18.semillas_rama(rama, "2024061600")[0], originales[rama])

    def test_exportacion_bloqueada_antes_de_entrenar(self):
        with TemporaryDirectory() as raiz, patch.object(v18, "_mps") as mps:
            experimento = Path(raiz)
            v18._guardar_json(experimento / "resultados_v18.json", {
                "configuracion": {"cortes": v18.CORTES},
                "resumen": {"aceptado": False}, "mps_disponible": False, "detalle": [],
            })
            destino = experimento / "candidato"
            with self.assertRaisesRegex(ValueError, "causal MPS aprobado"):
                v18.exportar(experimento, experimento, destino)
            mps.assert_not_called()
            self.assertFalse(destino.exists())
