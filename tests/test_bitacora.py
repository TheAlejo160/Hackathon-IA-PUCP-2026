import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from train.bitacora import CANALES, EPSILON, EXTREMOS, gate, registrar


def fila(tramo="horario CSV", delta=0.001):
    extremos = {clave: {"rmse": 2.0, "n": 40} for clave in EXTREMOS}
    return dict(
        corte="2024061600", tramo=tramo, delta=delta,
        rmse=dict.fromkeys(CANALES, 2.0), rmse_base=dict.fromkeys(CANALES, 2.0),
        extremos={clave: valor.copy() for clave, valor in extremos.items()},
        extremos_base=extremos,
    )


class GateTests(unittest.TestCase):
    def test_acepta_todos_por_encima_de_epsilon(self):
        csv, todas = fila(), fila("todas las horas", EPSILON + 0.000001)
        csv["rmse"]["U"] = csv["rmse_base"]["U"] * 1.005
        resultado = gate([csv, todas])
        self.assertEqual(resultado["veredicto"], "pasa_desarrollo")
        self.assertEqual(resultado["tramos"], 2)

    def test_empate_cubre_ambos_bordes(self):
        for delta in (-EPSILON, 0, EPSILON):
            with self.subTest(delta=delta):
                resultado = gate([fila(), fila("todas las horas", delta)])
                self.assertEqual(resultado["veredicto"], "empate")

    def test_perdida_rechaza_aunque_haya_empate(self):
        resultado = gate([fila(delta=0), fila("todas las horas", -EPSILON - 0.000001)])
        self.assertEqual(resultado["veredicto"], "rechazo")
        self.assertIn("pérdida", resultado["razones"][0])

    def test_regresion_por_canal_o_extremo_rechaza_con_skill_positivo(self):
        csv = fila()
        csv["rmse"]["V"] = 2.011
        self.assertEqual(gate([csv])["veredicto"], "rechazo")
        csv["rmse"]["V"] = 2.0
        csv["extremos"]["RH_seca"]["rmse"] = 2.011
        self.assertEqual(gate([csv])["veredicto"], "rechazo")
        excepcion = {"extremos": {"RH_seca": 0.01}}
        self.assertEqual(gate([csv], guardrails=excepcion)["veredicto"], "pasa_desarrollo")

    def test_nada_que_evaluar_y_metricas_incompletas(self):
        self.assertEqual(gate([])["veredicto"], "rechazo")
        csv = fila()
        csv["extremos_base"] = None
        self.assertEqual(gate([csv])["veredicto"], "rechazo")
        csv["extremos"], csv["extremos_base"] = {}, {}
        self.assertEqual(gate([csv])["veredicto"], "pasa_desarrollo")
        del csv["rmse"]["T"]
        self.assertTrue(gate([csv])["guardrails_sin_datos"])

    def test_rechaza_tramos_duplicados(self):
        self.assertEqual(gate([fila(), fila()])["veredicto"], "rechazo")


class RegistrarTests(unittest.TestCase):
    def test_deduplica_por_hash_y_preserva_historial_en_una_revision(self):
        tramos = [fila(), fila("todas las horas")]
        detalle = [
            dict(corte=f["corte"], tramo=f["tramo"], v14=0.4, v15=0.401,
                 rmse_v14=f["rmse_base"], rmse_v15=f["rmse"],
                 extremos_v14=f["extremos_base"], extremos_v15=f["extremos"])
            for f in tramos
        ]
        informe = dict(git_revision="abc123", dispositivo="CPU", detalle=detalle)
        with TemporaryDirectory() as temp:
            raiz = Path(temp)
            fuente = raiz / "resultados_v15.json"
            salida = raiz / "bitacora"
            registro = salida / "registro.jsonl"
            fuente.write_text(json.dumps(informe))
            copia = raiz / "resultados_v15_copia.json"
            copia.write_bytes(fuente.read_bytes())

            nuevas = registrar([fuente, copia], salida)
            self.assertEqual(len(nuevas), 2)
            original = registro.read_bytes()
            self.assertEqual(registrar([copia], salida), [])
            self.assertEqual(registro.read_bytes(), original)
            self.assertEqual(nuevas[0]["sha256"], hashlib.sha256(fuente.read_bytes()).hexdigest())
            self.assertEqual(nuevas[0]["git_revision"], "abc123")
            self.assertEqual(nuevas[0]["gate"], "pasa_desarrollo")
            self.assertIsNone(nuevas[0]["sesgo"])

            detalle[0]["v15"] = 0.39
            fuente.write_text(json.dumps(informe))
            revision = registrar([fuente], salida)
            self.assertEqual(len(revision), 2)
            self.assertTrue(registro.read_bytes().startswith(original))
            self.assertEqual(revision[0]["gate"], "rechazo")


if __name__ == "__main__":
    unittest.main()
