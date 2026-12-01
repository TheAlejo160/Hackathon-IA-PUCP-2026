import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import requests

from app.calibracion import Corrector
from app.especialista import Especialista
from app.consultas import HORAS_GFS, interpretar, intervalo
from app.modelo import ventanas
from app.modelo_hibrido import ModeloHibrido, interpolar_gfs
from app.servidor import Ciclo, Pronostico, tema_de


class ModeloFalso:
    grilla = SimpleNamespace(forma=(2, 2), lats=np.array([-10.0, -9.0]),
                             lons=np.array([-78.0, -77.0]), dem=np.array([[4200,3800],[4000,3600]]))

    def predecir(self, x, tiempos):
        valores = np.broadcast_to([70, 271, 3, 4], (len(tiempos), 2, 2, 4))
        return valores.astype(np.float32)


class CordilleraTest(unittest.TestCase):
    def test_afinidad_supervisada_distingue_termodinamica_y_viento(self):
        estado = {
            "sup_media": np.zeros((2, 1), dtype=np.float32),
            "sup_escala": np.ones((2, 1), dtype=np.float32),
            "sup_proyeccion": np.array([[[1]], [[2]]], dtype=np.float32),
            "sup_vectores": np.array([[[0], [2]], [[2], [4]]], dtype=np.float32),
            "sup_distancia": np.array([1, 4], dtype=np.float32),
            "ancla_clima_gfs": None,
            "reg_esc_error": None,
        }
        a, b = Especialista(estado).distancias(np.array([[0], [2]], dtype=np.float32))
        np.testing.assert_array_equal(a, [[0, 4], [4, 0]])
        np.testing.assert_array_equal(b, [[1, 4], [1, 0]])

    def test_experto_horario_respeta_la_confianza_y_limita_la_humedad(self):
        regional = np.array([[[80., 270., 0., 0.]]], dtype=np.float32)
        especialista = regional + np.array([[[10., 5., 4., -4.]]], dtype=np.float32)
        horario = regional + np.array([[[30., 4., 2., -2.]]], dtype=np.float32)
        modelo = SimpleNamespace(
            predecir_campos_regionales=lambda *_: (regional, None, especialista, horario),
            predecir_espacial=lambda *_: regional,
            corrector=None,
            regla_viento_v=None, sesgo_temperatura=None,
            especialista=SimpleNamespace(estado={"peso": np.float32(.2)}),
            horario={"confianza": np.float32(.5), "peso": np.array([.8, .25, .5, .5], dtype=np.float32)},
        )
        estimado = ModeloHibrido.predecir(modelo, np.zeros((1, 3, 2, 2, 4)), ["2024061600"])
        np.testing.assert_allclose(estimado, [[[100., 271.375, 1.2, -1.2]]], rtol=0, atol=.00001)

    def test_anclaje_usa_el_gfs_actual_y_el_peso_por_variable(self):
        x = np.arange(48, dtype=np.float32).reshape(1, 3, 2, 2, 4)
        grilla = SimpleNamespace(vecinos=np.arange(4).reshape(4, 1),
                                 coeficientes=np.full((4, 1), .25, dtype=np.float32))
        np.testing.assert_array_equal(interpolar_gfs(grilla, x), [[[38., 39., 40., 41.]]])

        regional = np.array([[[99., 270., 0., 0.]]], dtype=np.float32)
        anclado = regional + np.array([[[1., 5., 5., -5.]]], dtype=np.float32)
        previo = regional + np.array([[[1., 1., 0., 0.]]], dtype=np.float32)
        modelo = SimpleNamespace(
            predecir_campos_regionales=lambda *_: (regional, anclado, None, None),
            predecir_espacial=lambda *_: regional,
            corrector=SimpleNamespace(aplicar=lambda *_: previo.copy()),
            regla_viento_v=None, sesgo_temperatura=None,
            ancla={"peso": np.array([.2, .4, .2, .2], dtype=np.float32)},
        )
        estimado = ModeloHibrido.predecir(modelo, x, ["2024061600"])
        np.testing.assert_array_equal(estimado, [[[100., 273., 1., -1.]]])

    def test_v11_selecciona_por_celda_y_corrige_temperatura(self):
        regional = np.array([[[60., 270., 1., 0.], [70., 280., 2., 0.]]], dtype=np.float32)
        especialista = regional + np.array([0., 0., 0., 4.], dtype=np.float32)
        horario = regional + np.array([0., 0., 0., 8.], dtype=np.float32)
        modelo = SimpleNamespace(
            predecir_campos_regionales=lambda *_: (regional, None, especialista, horario),
            predecir_espacial=lambda *_: regional,
            corrector=None, grilla=None,
            especialista=SimpleNamespace(estado={"peso": np.float32(.25)}),
            horario={"confianza": np.float32(1), "peso": np.array([0., 0., 0., .25], dtype=np.float32)},
            regla_viento_v=np.array([0, 65, 0, .1, 2, .1]),
            mascara_viento_v=None,
            sesgo_temperatura=np.array([.25, -.5], dtype=np.float32),
        )
        with patch("app.modelo_hibrido.atributos_expertos", return_value=np.array([[[60.], [70.]]])):
            estimado = ModeloHibrido.predecir(modelo, np.zeros((1, 3, 2, 2, 4)), ["2024061600"])
        np.testing.assert_allclose(estimado, [[[60., 270.25, 1., 2.475], [70., 279.5, 2., 3.275]]],
                                   rtol=0, atol=.00001)

    def test_correccion_respeta_limites_fisicos(self):
        grilla = SimpleNamespace(dem=ModeloFalso.grilla.dem, terreno=np.zeros((4, 5), dtype=np.float32))
        estado = dict(corr_media=np.zeros(1), corr_desv=np.ones(1), corr_proyeccion=np.zeros((1, 1)),
                      corr_coeficientes=np.array([[0., 80., -80., 80.], [100., 0., 0., 0.], [0., 0., 0., 0.],
                                                    [0., 0., 0., 0.]]))
        base = np.array([[[99., 270., 0., 0.], [1., 270., 0., 0.],
                          [50., 270., 0., 0.], [50., 270., 0., 0.]]], dtype=np.float32)
        with patch("app.calibracion.rasgos", return_value=np.array([[[1.], [-1.], [1.], [-1.]]])):
            estimado = Corrector(grilla, estado).aplicar(None, np.array([0]), base, base)
        np.testing.assert_array_equal(estimado[0, :, 0], [100, 0, 55, 45])
        np.testing.assert_array_equal(estimado[0, :, 1:], [[270.625, -1., 1.]] * 4)
        np.testing.assert_array_equal(base[0, :, 0], [99, 1, 50, 50])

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
                self.assertEqual(dato["origen"], "actualizando")
                self.assertEqual(dato["tiempos"], tiempos[1:].tolist())
                recuperado.esperar_cambio(dato["version"], segundos=2)
                self.assertEqual(recuperado.consultar(-9.0, -77.0, "humedad")["origen"],
                                 "caché sin actualizar")
                gfs.assert_called_once()
            with patch("app.servidor.time.time", return_value=ahora + 4 * 3600), patch(
                "app.servidor.get_gfs_forecast", side_effect=requests.ConnectionError
            ):
                with self.assertRaises(RuntimeError):
                    recuperado.consultar(-9.0, -77.0, "helada")

    def test_interpretacion_de_parafrasis(self):
        casos = [
            ("¿En qué momento amainará la brisa?", "viento", "min"),
            ("¿Cuándo soplará más fuerte?", "viento", "max"),
            ("¿Cuál será la intensidad promedio del ventarrón?", "viento", "media"),
            ("¿Cuándo estará más seco el aire?", "humedad", "min"),
            ("¿Qué tan húmedo estará?", "humedad", "max"),
            ("¿Cuál será la humedad media mañana temprano?", "humedad", "media"),
            ("¿A qué hora hará más frío hoy?", "temperatura", "min"),
            ("¿Cuándo estará más caliente?", "temperatura", "max"),
            ("¿Cuál es la temperatura media en las próximas 12 horas?", "temperatura", "media"),
            ("¿Temperatura al mediodía?", "temperatura", "hora"),
            ("¿A qué hora habrá escarcha?", "temperatura", "min"),
            ("¿Viento más ligero?", "viento", "min"),
            ("¿Qué temperatura va a hacer de media durante el resto de la jornada?", "temperatura", "media"),
            ("¿Cuál será la temperatua promediada?", "temperatura", "media"),
            ("¿La temperatura promeido?", "temperatura", "media"),
            ("¿Cuál será el valor más bajo de temperatura?", "temperatura", "min"),
            ("¿Hasta dónde llega el pico de calor?", "temperatura", "max"),
            ("¿Cuándo pega menos el viento?", "viento", "min"),
            ("¿A qué hora soplará con menos fuerza durante las próximas seis horas?", "viento", "min"),
            ("¿En qué zona estará más húmedo?", "humedad", "max"),
            ("¿Cuánto viento va a hacer en promedio de aquí a tres horas?", "viento", "media"),
        ]
        for pregunta, variable, operacion in casos:
            with self.subTest(pregunta=pregunta):
                consulta = interpretar(pregunta)
                self.assertEqual((consulta.variable, consulta.operaciones), (variable, (operacion,)))
        for pregunta in ("¿Dirección del viento?", "¿Lloverá con viento?", "¿Humedad del suelo?",
                         "¿Y el mínimo del dólar?", "¿Viento y humedad?", "¿Temperatura a las 12:30?",
                         "¿Viento ayer?", "¿Habrá helada a 2 °C?", "¿Pico de viento en 40 horas?",
                         "¿Cuánto supera el viento máximo a su media diaria?"):
            with self.subTest(pregunta=pregunta), self.assertRaises(ValueError):
                interpretar(pregunta, "viento máximo")

    def test_resultados_con_horas_y_viento_variables(self):
        ahora = datetime(2026, 11, 30, 22, tzinfo=timezone.utc)
        tiempos = np.array([(ahora + timedelta(hours=i)).strftime("%Y%m%d%H") for i in range(16)])
        valores = np.broadcast_to([60, 273, 0, 0], (len(tiempos), 2, 2, 4)).copy().astype("float32")
        valores[:, :, :, 3] = np.arange(len(tiempos))[:, None, None]
        valores[:, 0, 0, 3] += 1
        with tempfile.TemporaryDirectory() as carpeta, patch("app.servidor.time.time", return_value=ahora.timestamp()):
            p = Pronostico(ModeloFalso(), Path(carpeta) / "cache.npz")
            p.ciclo = Ciclo(valores, tiempos, ahora.timestamp())

            def consultar(q, contexto=None):
                return p.consultar(-9, -77, q, contexto)

            r = consultar("¿Mínimo, máximo y promedio del viento en las próximas 3 horas?")
            self.assertEqual([d["extremo"] for d in r["resultados"]], [0, 7.2, 3.6])
            self.assertEqual([d["hora"] for d in r["resultados"]], [tiempos[0], tiempos[2], None])
            self.assertEqual(r["mapa"], [[3.6, 0], [0, 0]])
            regional = consultar("¿En qué zona hará más viento?")
            self.assertTrue(regional["regional"])
            self.assertEqual(regional["celda"], [-10, -78])
            self.assertEqual(regional["extremo"], 57.6)
            self.assertEqual(consultar("viento dentro de cuatro horas")["hora"], tiempos[4])
            compuesta = consultar("Temperatura media y viento máximo durante las próximas tres horas")
            self.assertEqual(compuesta["tiempos"], tiempos[:3].tolist())
            self.assertEqual(compuesta["otros_campos"][0]["resultados"][0]["extremo"], 7.2)
            self.assertEqual(consultar("viento en las próximas tres horas")["tiempos"], tiempos[:3].tolist())
            r = consultar("¿Cuál será la máxima del viento mañana entre las 00:00 y las 06:00?")
            self.assertEqual(r["tiempos"], tiempos[7:14].tolist())
            r = consultar("¿Y el mínimo?", r["contexto"])
            self.assertEqual(r["tiempos"], tiempos[7:14].tolist())
            self.assertEqual(r["hora"], tiempos[7])
            self.assertEqual(r["extremo"], 25.2)
            r = consultar("viento a las 6 de la tarde")
            self.assertEqual(r["hora"], tiempos[1])
            self.assertEqual(r["operacion"], "hora")
            r = consultar("¿Superará el viento los 2 m/s?")
            self.assertEqual(r["umbral"]["valor"], 7.2)
            self.assertEqual(r["umbral"]["horas"], tiempos[3:].tolist())
            with self.assertRaisesRegex(ValueError, "no cubre"):
                consultar("viento mañana a las 15:00")

    def test_priorizar_por_primera_hora_bajo_cero(self):
        ahora = datetime(2026, 11, 30, 22, tzinfo=timezone.utc)
        tiempos = np.array(["2026113022", "2026113023", "2026120100"])
        valores = np.broadcast_to([60, 280, 0, 0], (3, 2, 2, 4)).copy().astype("float32")
        valores[:, 0, 0, 1] = [270, 271, 280]
        valores[:, 0, 1, 1] = [279, 269, 266]
        with tempfile.TemporaryDirectory() as carpeta, patch("app.servidor.time.time", return_value=ahora.timestamp()):
            p = Pronostico(ModeloFalso(), Path(carpeta) / "cache.npz")
            p.ciclo = Ciclo(valores, tiempos, ahora.timestamp())
            r = p.consultar(-9, -77, "¿Qué parcelas reviso primero por helada hoy?")
        self.assertEqual(r["accion"], "priorizar_helada")
        self.assertEqual([d["inicio"] for d in r["prioridades"]], tiempos[:2].tolist())
        self.assertEqual([d["altitud"] for d in r["prioridades"]], [4200, 3800])
        self.assertEqual([d["horas"] for d in r["prioridades"]], [2, 2])

    def test_cobertura_de_manana_en_lima(self):
        inicio = datetime(2026, 11, 30, 5, tzinfo=timezone.utc)
        tiempos = np.array([(inicio + timedelta(hours=i)).strftime("%Y%m%d%H") for i in range(HORAS_GFS)])
        manana = interpretar("temperatura media mañana")
        self.assertEqual(intervalo(manana, tiempos, inicio.timestamp()), (24, 48))
        hoy = interpretar("viento hoy a las 7:00")
        mismo_reloj_manana = interpretar("viento mañana a las 7:00")
        self.assertEqual(intervalo(hoy, tiempos, inicio.timestamp()), (7, 8))
        self.assertEqual(intervalo(mismo_reloj_manana, tiempos, inicio.timestamp()), (31, 32))
        with self.assertRaisesRegex(ValueError, "no cubre"):
            intervalo(mismo_reloj_manana, tiempos[:24], inicio.timestamp())

    def test_consultas_simultaneas_durante_actualizacion(self):
        inicio = datetime(2026, 11, 30, 23, tzinfo=timezone.utc)
        ahora = inicio.timestamp()
        tiempos = np.array(["2026113022", "2026113023", "2026120100"])
        esperando, liberar = Event(), Event()

        def descargar(**kwargs):
            esperando.set()
            if not liberar.wait(3):
                raise RuntimeError("El test no liberó la descarga.")
            return np.arange(3), tiempos

        with tempfile.TemporaryDirectory() as carpeta, patch("app.servidor.time.time", return_value=ahora), patch(
            "app.servidor.get_gfs_forecast", side_effect=descargar
        ) as gfs, ThreadPoolExecutor(max_workers=4) as ejecutor:
            p = Pronostico(ModeloFalso(), Path(carpeta) / "cache.npz")
            p.ciclo = Ciclo(np.broadcast_to([93, 280, 0, 0], (3, 2, 2, 4)), tiempos, ahora - 3601)
            try:
                futuros = [ejecutor.submit(p.consultar, -9, -77, "humedad") for _ in range(4)]
                self.assertTrue(esperando.wait(1))
                for futuro in futuros:
                    resultado = futuro.result(timeout=1)
                    self.assertEqual(resultado["origen"], "actualizando")
                    self.assertEqual(resultado["extremo"], 93)
                    self.assertEqual(resultado["tiempos"], tiempos[1:].tolist())
            finally:
                liberar.set()
            self.assertTrue(p.esperar_cambio(resultado["version"], segundos=2))
            self.assertEqual(p.consultar(-9, -77, "humedad")["extremo"], 70)
            gfs.assert_called_once()


if __name__ == "__main__":
    unittest.main()
