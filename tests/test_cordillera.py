import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import requests

from app.modelo import ventanas
from app.servidor import Pronostico, tema_de


class ModeloFalso:
    grilla = SimpleNamespace(forma=(2, 2), lats=np.array([-10.0, -9.0]),
                             lons=np.array([-78.0, -77.0]))

    def predecir(self, x, tiempos):
        valores = np.broadcast_to([70, 271, 3, 4], (len(tiempos), 2, 2, 4))
        return valores.astype(np.float32)


class CordilleraTest(unittest.TestCase):
    def test_ventanas_respetan_horas_faltantes(self):
        x = np.arange(3)
        tiempos = ["2024113023", "2024120100", "2024120102"]
        np.testing.assert_array_equal(ventanas(x, tiempos), [[0, 0, 0], [1, 0, 1], [1, 2, 2]])

    def test_tematicas(self):
        self.assertEqual(tema_de("¿Habrá frío o helada?"), "helada")
        self.assertEqual(tema_de("¿Cuál será el viento máximo?"), "viento")
        self.assertEqual(tema_de("¿Qué tan húmedo estará?"), "humedad")
        self.assertEqual(tema_de("¿Cuál será la temperatura máxima?"), "calor")
        with self.assertRaises(ValueError):
            tema_de("¿Lloverá?")
        with self.assertRaises(ValueError):
            tema_de("¿Habrá ráfagas?")

    def test_cache_reutiliza_pronostico_y_respalda_un_fallo(self):
        ahora = datetime(2026, 11, 29, 15, tzinfo=timezone.utc).timestamp()
        tiempos = np.array(["2026112915", "2026112916", "2026112917"])
        modelo = ModeloFalso()
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "cache.npz"
            pronostico = Pronostico(modelo, ruta)
            with patch("app.servidor.time.time", return_value=ahora), patch(
                "app.servidor.get_gfs_forecast", return_value=(np.arange(3), tiempos)
            ) as gfs:
                dato = pronostico.consultar(-9.0, -77.0, "helada")
                self.assertEqual(dato["origen"], "actualizado")
                self.assertTrue(dato["helada"])
                self.assertEqual(pronostico.consultar(-9.0, -77.0, "viento")["extremo"], 18)
                gfs.assert_called_once()
            recuperado = Pronostico(modelo, ruta)
            with patch("app.servidor.time.time", return_value=ahora + 3660), patch(
                "app.servidor.get_gfs_forecast", side_effect=requests.ConnectionError
            ) as gfs:
                dato = recuperado.consultar(-9.0, -77.0, "helada")
                self.assertEqual(dato["origen"], "caché sin actualizar")
                self.assertEqual(dato["tiempos"], tiempos[1:].tolist())
                recuperado.consultar(-9.0, -77.0, "humedad")
                gfs.assert_called_once()
            with patch("app.servidor.time.time", return_value=ahora + 4 * 3600), patch(
                "app.servidor.get_gfs_forecast", side_effect=requests.ConnectionError
            ):
                with self.assertRaises(RuntimeError):
                    recuperado.consultar(-9.0, -77.0, "helada")


if __name__ == "__main__":
    unittest.main()
