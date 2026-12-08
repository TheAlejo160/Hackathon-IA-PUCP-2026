import ast
import hashlib
import importlib.util
import inspect
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app import modelo_v17
from app.modelo_v17 import (
    ALPHA_RFF, PESO_H0, PESO_U5_H0, VERSION_ESTADO, cargar_correccion, leer_manifiesto, mascara_h0,
)

ROOT = Path(__file__).resolve().parents[1]

BLOQUEAR_TORCH = """
import importlib.abc, sys
class SinTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, nombre, ruta=None, objetivo=None):
        if nombre == "torch" or nombre.startswith("torch."):
            raise ImportError("app importó " + nombre)
sys.meta_path.insert(0, SinTorch())
import app.servidor, app.modelo, app.modelo_v17
print("ok")
"""


def _sha(ruta):
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


class ModeloV17Test(unittest.TestCase):
    def test_app_no_importa_torch(self):
        for archivo in sorted((ROOT / "app").glob("*.py")):
            arbol = ast.parse(archivo.read_text(encoding="utf-8"))
            for nodo in ast.walk(arbol):
                nombres = ([a.name for a in nodo.names] if isinstance(nodo, ast.Import)
                           else [nodo.module or ""] if isinstance(nodo, ast.ImportFrom) else [])
                for nombre in nombres:
                    self.assertFalse(nombre.split(".")[0] == "torch", f"{archivo.name} importa {nombre}")

    def test_visor_carga_sin_torch(self):
        resultado = subprocess.run([sys.executable, "-c", BLOQUEAR_TORCH], cwd=ROOT,
                                   capture_output=True, text=True, timeout=120)
        self.assertEqual(resultado.returncode, 0, resultado.stderr)
        self.assertIn("ok", resultado.stdout)

    def test_h0_usa_hora_utc(self):
        tiempos = np.array(["2026120900", "2026120905", "2026120823", "2026120819"])
        self.assertEqual(mascara_h0(tiempos).tolist(), [True, False, False, False])
        # Open-Meteo entrega "YYYY-MM-DDTHH:MM" en GMT; gfs_forecast lo convierte sin cambiar la hora.
        convertido = "2026-12-09T00:00".replace("-", "").replace("T", "")[:10]
        self.assertTrue(mascara_h0(np.array([convertido]))[0])

    def test_manifiesto_verifica_hashes_y_partes(self):
        with tempfile.TemporaryDirectory() as carpeta:
            carpeta = Path(carpeta)
            for nombre in ("a.npz", "b.npz", "c.npz"):
                (carpeta / nombre).write_bytes(nombre.encode())
            manifiesto = carpeta / "m.json"

            def escribir(**partes):
                manifiesto.write_text(json.dumps(partes), encoding="utf-8")

            escribir(v14={"ruta": "a.npz", "sha256": _sha(carpeta / "a.npz")},
                     v11={"ruta": "b.npz", "sha256": _sha(carpeta / "b.npz")})
            archivos, hashes = leer_manifiesto(manifiesto)
            self.assertEqual(set(archivos), {"v14", "v11"})
            self.assertEqual(hashes["v14"], _sha(carpeta / "a.npz"))

            escribir(v14={"ruta": "a.npz", "sha256": "0" * 64},
                     v11={"ruta": "b.npz", "sha256": _sha(carpeta / "b.npz")})
            with self.assertRaisesRegex(ValueError, "SHA-256 de v14"):
                leer_manifiesto(manifiesto)

            escribir(v14={"ruta": "a.npz", "sha256": _sha(carpeta / "a.npz")},
                     v11={"ruta": "b.npz", "sha256": _sha(carpeta / "b.npz")},
                     correccion={"ruta": "c.npz", "sha256": _sha(carpeta / "c.npz")})
            with self.assertRaisesRegex(ValueError, "requiere v10"):
                leer_manifiesto(manifiesto)

            escribir(v14={"ruta": "falta.npz", "sha256": "0" * 64},
                     v11={"ruta": "b.npz", "sha256": _sha(carpeta / "b.npz")})
            with self.assertRaises(FileNotFoundError):
                leer_manifiesto(manifiesto)

    def test_correccion_exige_sus_bases(self):
        rng = np.random.default_rng(0)
        tensores = {
            "h0_media": rng.normal(size=(1, 6, 13)).astype(np.float32),
            "h0_desviacion": np.ones((1, 6, 13), np.float32),
            "h0_coeficientes": rng.normal(size=(6, 18, 4)).astype(np.float32),
            "rff_media": np.zeros(52, np.float32),
            "rff_desviacion": np.ones(52, np.float32),
            "rff_proyeccion": rng.normal(size=(52, 384)).astype(np.float32),
            "rff_coeficientes": rng.normal(size=(821, 4)).astype(np.float32),
        }
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "correccion_v17.npz"
            np.savez_compressed(ruta, **tensores, base_v14_sha256=np.array("a" * 64),
                                base_v10_sha256=np.array("b" * 64), version=np.int32(VERSION_ESTADO),
                                alpha_rff=ALPHA_RFF, peso_h0=PESO_H0, peso_u5_h0=PESO_U5_H0)
            h0, rff = cargar_correccion(ruta, "a" * 64, "b" * 64)
            self.assertEqual(h0[2].shape, (6, 18, 4))
            self.assertEqual(rff[3].shape, (821, 4))
            with self.assertRaisesRegex(ValueError, "otro checkpoint V14"):
                cargar_correccion(ruta, "c" * 64, "b" * 64)
            with self.assertRaisesRegex(ValueError, "otro checkpoint V10"):
                cargar_correccion(ruta, "a" * 64, "c" * 64)

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "PyTorch no está instalado")
    def test_funciones_copiadas_sin_cambios(self):
        """Cada función NumPy de app/modelo_v17.py debe ser idéntica a la del entrenador."""
        import train.entrenar_v13 as e13
        import train.entrenar_v14 as e14
        import train.experimento_v13 as x13
        import train.experimento_v14 as x14
        import train.experimento_v17 as x17

        origen = {
            e13: ("_conv2d_np", "_group_norm_np", "_silu_np", "_sigmoid_np", "_avg_pool2d_np",
                  "_bilinear_np", "_bloque_u2_np", "_bloque_u3_np", "_bloque_se_np",
                  "_cargar_rama_f32", "predecir_u2_numpy", "predecir_u3_numpy", "predecir_u4_numpy"),
            x13: ("interpolar_paso", "construir_entradas_downscaler", "rasgos_sinopticos_18"),
            x14: ("rasgos_sinopticos_26", "construir_entradas_u5"),
            e14: ("_ciclo_mat", "_softplus_np", "_layer_norm_np", "_bloque_se_film_np",
                  "_proyectar_geo_np", "_reconstruir_fisico_u5_np", "predecir_u5_numpy",
                  "predecir_m1_numpy"),
            x17: ("interpolar_alrededor", "preparar_gfs", "caracteristicas_h0", "predecir_h0",
                  "caracteristicas_rff", "_rff", "predecir_rff"),
        }
        for modulo, nombres in origen.items():
            for nombre in nombres:
                self.assertEqual(inspect.getsource(getattr(modelo_v17, nombre)),
                                 inspect.getsource(getattr(modulo, nombre)), nombre)
        for nombre in ("PESO_V14_U2", "PESO_V14_U3", "PESO_V14_U4", "PESO_V14_U5", "PESO_V14_M1"):
            np.testing.assert_array_equal(getattr(modelo_v17, nombre), getattr(e14, nombre))
        for nombre in ("ESCALAS", "ALPHA_RFF", "PESO_H0", "PESO_U5_H0"):
            np.testing.assert_array_equal(getattr(modelo_v17, nombre), getattr(x17, nombre))
        self.assertEqual(modelo_v17.VERSION_ESTADO, x17.VERSION_ESTADO)


if __name__ == "__main__":
    unittest.main()
