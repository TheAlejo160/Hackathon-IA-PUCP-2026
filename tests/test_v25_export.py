import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from app import modelo_v17 as producto
from train import experimento_v25, exportar_v25


class ExportarV25Test(unittest.TestCase):
    def test_gate_rechaza_antes_de_mps_y_de_crear_destino(self):
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "resultados_v25.json"
            destino = Path(carpeta) / "candidato"
            informes = [{}, {"resumen": None}]
            informes.extend({"resumen": {"aprobado": valor}} for valor in (False, 1, "true"))
            with patch.object(exportar_v25, "RESULTADOS", ruta), patch.object(exportar_v25.v18, "_mps") as mps:
                with self.assertRaisesRegex(ValueError, r"V25 requiere resumen\.aprobado = true"):
                    exportar_v25.exportar(destino)
                for informe in informes:
                    ruta.write_text(json.dumps(informe), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, r"V25 requiere resumen\.aprobado = true"):
                        exportar_v25.exportar(destino)
                mps.assert_not_called()
                self.assertFalse(destino.exists())

    def test_manifiesto_v25_verifica_tambien_los_estados_u5_de_v18(self):
        with tempfile.TemporaryDirectory() as carpeta:
            destino = Path(carpeta).resolve()
            base = destino / "base.npz"
            estados_v18 = tuple(destino / ruta.name for ruta in producto.ESTADOS_V18)
            rutas = producto.rutas_estados_v23(destino)
            rutas[0].parent.mkdir()
            for ruta in (base, *estados_v18, *rutas):
                np.savez(ruta)
            manifiesto = destino / "verificacion_v25.json"
            manifiesto.write_text(json.dumps({"sha256": {
                str(ruta): producto.sha256(ruta) for ruta in (base, *estados_v18[:4], *estados_v18[6:], *rutas)
            }}), encoding="utf-8")
            with patch.multiple(producto, ESTATICOS=base, PESOS_V10=base, PESOS_V11=base, PESOS_V14=base,
                                CORRECCION_V17=base, ESTADOS_V18=estados_v18), patch.object(
                producto.ModeloV17, "__init__", return_value=None,
            ) as iniciar:
                producto.ModeloV17.desde_v25(destino)
                iniciar.assert_called_once_with(destino_v25=destino, ruta=manifiesto)
                iniciar.reset_mock()
                np.savez(estados_v18[-1], cambiado=True)
                with self.assertRaisesRegex(ValueError, "SHA-256 del insumo V25"):
                    producto.ModeloV17.desde_v25(destino)
                iniciar.assert_not_called()

    def test_mezcla_y_ridge_usan_la_misma_u5_dividida_en_v25(self):
        def mapa(inicio):
            valores = [inicio, 280 + inicio, inicio + 3, -inicio - 4]
            return np.broadcast_to(np.array(valores, dtype=np.float32), (2, 1, 4)).copy()

        modelo = object.__new__(producto.ModeloV17)
        modelo.grilla = SimpleNamespace(forma=(1, 1))
        base = mapa(20)
        modelo.v11 = Mock(predecir=Mock(return_value=base))
        modelo.estado_v14 = {rama: mapa(n) for n, rama in enumerate(("u2", "u3", "u4", "u5", "m1"), 30)}
        modelo.estados_v18 = {
            rama: [{rama: mapa(n + 3)}, {rama: mapa(n + 6)}]
            for n, rama in enumerate(("u2", "u3", "u4", "u5"), 30)
        }
        reemplazos = {
            "u4": [{"u4": mapa(n)} for n in (40, 44, 48)],
            "u5": [{"u5": mapa(n)} for n in (50, 54, 58)],
        }
        modelo.correccion = None, None
        modelo.terreno = None
        cero = np.array([True, False])
        h0, rff = mapa(9)[:1], mapa(7)[1:]
        x = np.zeros((2, 3, 17, 13, 4), dtype=np.float32)
        tiempos = np.array(["2024070200", "2024070201"])

        ramas_v18 = dict(modelo.estado_v14)
        for rama, (primero, segundo) in modelo.estados_v18.items():
            ramas_v18[rama] = (ramas_v18[rama] + primero[rama] + segundo[rama]) / 3
        u4geo = (mapa(40) + mapa(44) + mapa(48)) / 3
        u5ancha = (mapa(50) + mapa(54) + mapa(58)) / 3
        esperados = {
            "v18": ramas_v18,
            "v23": ramas_v18 | {"u4": u4geo, "u5": u5ancha},
            "v25": experimento_v25.con_v25(ramas_v18, u4geo, u5ancha),
        }

        def predictor(rama):
            def predecir(grilla, estado, x, h):
                return estado[rama].copy()
            return predecir

        with patch.multiple(
            producto, predecir_u2_numpy=predictor("u2"), predecir_u3_numpy=predictor("u3"),
            predecir_u4_numpy=predictor("u4"), predecir_u4_geografica_numpy=predictor("u4"),
            predecir_u5_numpy=predictor("u5"), predecir_u5_ancha_numpy=predictor("u5"),
            predecir_m1_numpy=predictor("m1"), predecir_h0=Mock(return_value=h0),
            predecir_rff=Mock(return_value=rff), preparar_gfs=Mock(return_value=(base, base, base)),
            interpolar_paso=Mock(return_value=base),
        ), patch.object(modelo, "_expertos_v10", return_value=(None, None)):
            for version, ramas in esperados.items():
                with self.subTest(version=version):
                    modelo.version = version
                    modelo.estados_v23 = reemplazos if version != "v18" else {}
                    pred_base, u5 = modelo.predecir_v14(x, tiempos)
                    np.testing.assert_array_equal(u5, ramas["u5"])
                    mezcla = experimento_v25.mezcla(base, ramas)
                    np.testing.assert_array_equal(pred_base, mezcla)
                    esperado = experimento_v25.corregir(mezcla, ramas["u5"], cero, h0, rff)
                    np.testing.assert_array_equal(modelo.predecir(x, tiempos).reshape(2, 1, 4), esperado)


if __name__ == "__main__":
    unittest.main()
