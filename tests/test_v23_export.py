import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from app.calibracion import describir_relieve
from app.modelo import Grilla
from app import modelo_v17 as producto
from train import exportar_v23
from train.entrenar_v13 import exportar_estado_modelo
from train.experimento_u4_geografica import U4Geografica, mapa_sinoptico
from train.experimento_v13 import construir_entradas_downscaler, interpolar_paso, rasgos_sinopticos_18
from train.experimento_v14 import (
    UNetGeoMultiescala, construir_entradas_u5, rasgos_sinopticos_26, reconstruir_fisico_u5,
)
from train.experimento_v18_bagging import media_semillas
from train.experimento_v22_u5_ancha import ANCHO


class ParidadV23(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(23)
        self.gfs_lats = np.linspace(-2, -6, 17)
        self.gfs_lons = np.linspace(-80, -77, 13)
        self.grilla = Grilla({
            "gfs_lats": self.gfs_lats, "gfs_lons": self.gfs_lons,
            "wrf_lats": np.linspace(-5.75, -3.56, 70), "wrf_lons": np.linspace(-79.61, -78.17, 35),
            "dem": rng.uniform(100, 2400, (70, 35)).astype(np.float32),
        })
        self.terreno = describir_relieve(self.grilla)
        centro = np.array([63, 282, 1, -1], dtype=np.float32)
        escala = np.array([12, 4, 3, 3], dtype=np.float32)
        self.x = centro + escala * rng.standard_normal((2, 3, 17, 13, 4), dtype=np.float32)
        self.h = np.array([0, 17])
        self.clima_gfs = centro + rng.standard_normal((24, 2450, 4), dtype=np.float32)
        self.clima_des = self.clima_gfs + np.array([2, -1, 0.1, -0.3], dtype=np.float32)
        self.anomalia = interpolar_paso(self.grilla, self.x[:, 2]) - self.clima_gfs[self.h]
        self.base = self.clima_des[self.h] + self.anomalia
        self.esc_error = np.array([3, 0.7, 1.1, 1.3], dtype=np.float32)

    def normalizar(self, fino, sinoptico):
        media = fino.mean(axis=(0, 2, 3), keepdims=True)
        desv = fino.std(axis=(0, 2, 3), keepdims=True).clip(1e-4)
        gm = sinoptico.mean(axis=(0, 2, 3), keepdims=True)
        gs = sinoptico.std(axis=(0, 2, 3), keepdims=True).clip(1e-4)
        return (np.clip((fino - media) / desv, -6, 6), np.clip((sinoptico - gm) / gs, -6, 6),
                dict(media=media, desv=desv, gm=gm, gs=gs, esc_error=self.esc_error))

    @torch.no_grad()
    def test_u4_geografica_torch_cpu_vs_numpy(self):
        mapa = mapa_sinoptico(self.gfs_lats, self.gfs_lons, self.grilla.lats, self.grilla.lons)
        fino, sinoptico, meta = self.normalizar(
            construir_entradas_downscaler(self.grilla, self.terreno, self.x, self.h, self.base),
            rasgos_sinopticos_18(self.x),
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1701)
            modelo = U4Geografica(fino.shape[1], mapa=mapa).eval()
        estado = exportar_estado_modelo("v13_u4", modelo, dict(
            meta, base_ch=32, clima_gfs=self.clima_gfs, clima_des=self.clima_des,
        ))
        estado_geo = dict(estado, u4_geo=np.int8(1), u4_geo_indices=mapa[0], u4_geo_pesos=mapa[1])
        bruto, _ = modelo(torch.from_numpy(fino), torch.from_numpy(sinoptico))
        esperado = self.base + bruto.permute(0, 2, 3, 1).reshape(2, 2450, 4).numpy() * self.esc_error
        esperado[..., 0] = esperado[..., 0].clip(0, 100)
        actual = producto.predecir_u4_geografica_numpy(self.grilla, estado_geo, self.x, self.h, lote=1)
        np.testing.assert_allclose(actual, esperado, rtol=0, atol=1e-4)
        anterior = producto.predecir_u4_numpy(self.grilla, estado, self.x, self.h, lote=1)
        self.assertGreater(np.max(np.abs(actual - anterior)), 1e-2)

    @torch.no_grad()
    def test_u5_ancha_torch_cpu_vs_numpy(self):
        fino, sinoptico, meta = self.normalizar(
            construir_entradas_u5(self.grilla, self.terreno, self.x, self.h, self.base, self.anomalia),
            rasgos_sinopticos_26(self.x),
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1901)
            modelo = UNetGeoMultiescala(self.grilla, fino.shape[1], base=ANCHO["base_ch"],
                                       base_sin=ANCHO["base_sin"]).eval()
            for modulo in (modelo.e1, modelo.e2, modelo.cuello, modelo.d2, modelo.d1):
                modulo.film.weight.normal_(std=0.08)
                modulo.film.bias.normal_(std=0.08)
        estado = exportar_estado_modelo("v14_u5", modelo, dict(meta, base_ch=32, clima_des=self.clima_des))
        estado["ancla_clima_gfs"] = self.clima_gfs
        angulo = self.h.astype(np.float32) * np.float32(np.pi / 12.0)
        ciclo = np.stack((np.sin(angulo), np.cos(angulo), np.sin(2 * angulo), np.cos(2 * angulo)), axis=1)
        bruto, _ = modelo(torch.from_numpy(fino), torch.from_numpy(sinoptico), torch.from_numpy(ciclo))
        base = torch.from_numpy(self.base.reshape(2, 70, 35, 4).transpose(0, 3, 1, 2))
        esperado = reconstruir_fisico_u5(bruto, base, torch.from_numpy(self.esc_error).view(1, 4, 1, 1))
        esperado = esperado.permute(0, 2, 3, 1).reshape(2, 2450, 4).numpy()
        esperado[..., 0] = esperado[..., 0].clip(0, 100)
        actual = producto.predecir_u5_ancha_numpy(self.grilla, estado, self.x, self.h, lote=1)
        np.testing.assert_allclose(actual, esperado, rtol=0, atol=1e-4)

    def test_ajuste_oficial_construye_u5_ancha_en_cpu(self):
        class RedConstruida(Exception):
            pass

        def construir(*args, **kwargs):
            modelo = UNetGeoMultiescala(*args, **kwargs)
            pesos = modelo.state_dict()
            self.assertEqual(pesos["e1.base.conv1.weight"].shape[0], 48)
            self.assertEqual(pesos["sin_in.0.weight"].shape[0], 64)
            raise RedConstruida

        horas = np.arange(24)
        tiempos = np.array([f"20240630{hora:02d}" for hora in horas])
        x = np.tile(self.x, (12, 1, 1, 1, 1))
        entrada = self.grilla, self.terreno, x, horas, self.clima_des, tiempos
        original = exportar_v23.v14.UNetGeoMultiescala
        with tempfile.TemporaryDirectory() as carpeta, torch.random.fork_rng(devices=[]), patch.object(
            exportar_v23, "UNetGeoMultiescala", side_effect=construir,
        ) as construir_ancha, patch.object(exportar_v23.v14, "preparar_entrenamiento"):
            ruta = Path(carpeta) / "u5ancha-1901.npz"
            anclas = {"ancla_clima": self.clima_des, "ancla_clima_gfs": self.clima_gfs,
                      "v13_clima_des_delta": np.float32(0)}
            with self.assertRaises(RedConstruida):
                exportar_v23._estado_final(ruta, entrada, torch.device("cpu"), anclas, None, {})
            construir_ancha.assert_called_once()
            self.assertFalse(ruta.exists())
        self.assertIs(exportar_v23.v14.UNetGeoMultiescala, original)


class ExportarV23Test(unittest.TestCase):
    def test_carga_v23_valida_las_seis_semillas_y_sus_huellas(self):
        with tempfile.TemporaryDirectory() as carpeta:
            destino = Path(carpeta).resolve()
            rutas = producto.rutas_estados_v23(destino)
            rutas[0].parent.mkdir()
            for ruta in rutas:
                if ruta.stem.startswith("u4geo-"):
                    np.savez(ruta, u4_geo=np.int8(1), u4_geo_indices=np.zeros(1),
                             u4_geo_pesos=np.ones(1), v13_u4_salida_weight=np.zeros(1))
                else:
                    np.savez(ruta, v14_u5_e1_base_conv1_weight=np.zeros(48),
                             v14_u5_sin_in_0_weight=np.zeros(64))
            estados, huellas = producto._cargar_estados_v23(destino)
            self.assertEqual({rama: len(semillas) for rama, semillas in estados.items()}, {"u4": 3, "u5": 3})
            self.assertEqual(huellas, {ruta.stem: producto.sha256(ruta) for ruta in rutas})

            base = destino / "base.npz"
            np.savez(base)
            manifiesto = destino / "verificacion_v23.json"
            manifiesto.write_text(json.dumps({"sha256": {str(p): producto.sha256(p) for p in (base, *rutas)}}))
            with patch.multiple(producto, ESTATICOS=base, PESOS_V10=base, PESOS_V11=base, PESOS_V14=base,
                                CORRECCION_V17=base, ESTADOS_V18=(base,) * 4), patch.object(
                producto.ModeloV17, "__init__", return_value=None,
            ) as iniciar:
                producto.ModeloV17.desde_v23(destino)
                iniciar.assert_called_once_with(destino_v23=destino, ruta=manifiesto)
                iniciar.reset_mock()
                np.savez(rutas[-1], v14_u5_e1_base_conv1_weight=np.zeros(32),
                         v14_u5_sin_in_0_weight=np.zeros(48))
                with self.assertRaisesRegex(ValueError, "SHA-256 del insumo V23"):
                    producto.ModeloV17.desde_v23(destino)
                iniciar.assert_not_called()
            with self.assertRaisesRegex(ValueError, "Estado V23 incompatible"):
                producto._cargar_estados_v23(destino)

    def test_gate_rechaza_antes_de_mps_y_de_crear_destino(self):
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "resultados_v23.json"
            destino = Path(carpeta) / "candidato"
            with patch.object(exportar_v23, "RESULTADOS", ruta), patch.object(exportar_v23.v18, "_mps") as mps:
                with self.assertRaisesRegex(ValueError, "Falta el resultado causal"):
                    exportar_v23.exportar(destino)
                for aprobado in (False, 1, "true"):
                    ruta.write_text(json.dumps({"resumen": {"aprobado": aprobado}}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "resumen.aprobado"):
                        exportar_v23.exportar(destino)
                mps.assert_not_called()
                self.assertFalse(destino.exists())

    def test_u4_u5_reemplazan_las_tres_semillas_y_u2_u3_conservan_v18(self):
        modelo = object.__new__(producto.ModeloV17)
        modelo.grilla = None
        modelo.estado_v14 = {"mapa": np.array([1.2], dtype=np.float32)}
        modelo.estados_v18 = {r: [{"mapa": np.float32(s)} for s in (2.3, 3.4)] for r in ("u2", "u3")}
        modelo.estados_v23 = {r: [{"mapa": np.float32(s)} for s in (10.1, 20.2, 30.3)] for r in ("u4", "u5")}

        def predictor(grilla, estado, x, h):
            return np.atleast_1d(estado["mapa"]).copy()

        for rama in ("u2", "u3", "u4", "u5"):
            if rama in modelo.estados_v23:
                original, *extras = modelo.estados_v23[rama]
            else:
                original, extras = modelo.estado_v14, modelo.estados_v18[rama]
            esperado = media_semillas(predictor(None, original, None, None),
                                     [predictor(None, e, None, None) for e in extras])
            np.testing.assert_array_equal(modelo._predecir_rama(rama, predictor, None, None), esperado)
