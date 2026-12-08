import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

QISKIT_DISPONIBLE = all(importlib.util.find_spec(p) for p in ("qiskit", "qiskit_machine_learning"))
if QISKIT_DISPONIBLE:
    import torch

    from train import experimento_qiskit as exp


@unittest.skipUnless(QISKIT_DISPONIBLE, "Requiere el entorno opcional de Qiskit.")
class TestExperimentoQiskit(unittest.TestCase):
    def setUp(self):
        self.x = torch.from_numpy(np.random.default_rng(32).normal(size=(3, 6)).astype(np.float32))

    def test_forma_finitud_y_forma_invalida(self):
        for cuantico in (False, True):
            with self.subTest(cuantico=cuantico):
                modelo, _ = exp.construir_modelo(cuantico, 0)
                pred = modelo(self.x)
                self.assertEqual(pred.shape, (3, 1))
                self.assertTrue(torch.isfinite(pred).all())
                with self.assertRaises(RuntimeError):
                    modelo(self.x[:, :5])

    def test_simulacion_y_gradiente_contra_qiskit(self):
        rapido, est = exp.construir_modelo(True, 1)
        stock, _ = exp.construir_modelo(True, 1, referencia=True)
        xr, xs = (self.x.clone().requires_grad_() for _ in range(2))
        yr, ys = rapido(xr), stock(xs)
        torch.testing.assert_close(yr, ys, rtol=1e-6, atol=1e-7)
        yr.square().sum().backward()
        ys.square().sum().backward()
        torch.testing.assert_close(xr.grad, xs.grad, rtol=1e-5, atol=1e-7)
        for pr, ps in zip(rapido.parameters(), stock.parameters(), strict=True):
            torch.testing.assert_close(pr.grad, ps.grad, rtol=1e-5, atol=1e-7)
        self.assertEqual(est.evoluciones, len(xr) * (1 + 2 * (6 + 18)))
        self.assertEqual(est.expectativas, est.evoluciones * 6)

    def test_guardado_carga_determinista(self):
        with tempfile.TemporaryDirectory() as directorio:
            ruta = Path(directorio) / "estado.pt"
            for cuantico in (False, True):
                with self.subTest(cuantico=cuantico):
                    modelo, _ = exp.construir_modelo(cuantico, 0)
                    duplicado, _ = exp.construir_modelo(cuantico, 0)
                    optim = torch.optim.Adam(modelo.parameters(), lr=exp.LR)
                    con_pesos_iniciales = modelo(self.x)
                    torch.testing.assert_close(con_pesos_iniciales, duplicado(self.x), rtol=0, atol=0)
                    con_pesos_iniciales.square().mean().backward()
                    optim.step()
                    esperado = modelo(self.x).detach()
                    self.assertFalse(torch.equal(esperado, con_pesos_iniciales.detach()))
                    torch.save(modelo.state_dict(), ruta)
                    recargado, _ = exp.construir_modelo(cuantico, 2)
                    recargado.load_state_dict(torch.load(ruta, weights_only=True))
                    torch.testing.assert_close(recargado(self.x), esperado, rtol=0, atol=0)

    def test_fold_temporal_limites_y_cobertura(self):
        tiempos = np.array(["2024061600", "2024062300", "2024051500", "2024060100",
                            "2024051601", "2024051603", "2024051400", "2024051600"])
        horas = np.array([int(t[-2:]) for t in tiempos])
        presentes = np.array([True, True, True, True, True, True, False, True])
        ent, val = exp.dividir_fold(tiempos, horas, presentes, "2024051600", "2024060100")
        np.testing.assert_array_equal(ent, [2])
        np.testing.assert_array_equal(val, [5, 7])
        presentes[5] = False
        with self.assertRaises(ValueError):
            exp.dividir_fold(tiempos, horas, presentes, "2024051600", "2024060100")

    def test_identidad_rechaza_forma_ids_y_canales_no_corregidos(self):
        identidad = dict(run_id=np.array("prueba"), folds=np.array([c for c, _ in exp.FOLDS]),
                         semillas=np.array(exp.SEMILLAS), celdas=np.array([0, 1]))
        pred = {}
        for corte, _ in exp.FOLDS:
            identidad[f"tiempos_{corte}"] = np.array([corte])
            pred[f"pred_{corte}"] = np.zeros((3, 1, 2, 4))
        pred.update(identidad)
        exp.comprobar_identidad(pred, pred, identidad)
        clave = f"pred_{exp.FOLDS[0][0]}"
        for cambio in ({"run_id": np.array("otro")}, {"celdas": np.array([1, 0])},
                       {clave: np.zeros((3, 1, 1, 4))}, {clave: np.ones((3, 1, 2, 4))}):
            with self.subTest(clave=next(iter(cambio))):
                with self.assertRaises(ValueError):
                    exp.comprobar_identidad(pred, pred | cambio, identidad)

    def test_bootstrap_pareado_con_delta_constante(self):
        tiempos = np.array(["2024051600", "2024051603", "2024051700", "2024051800"])
        y = np.zeros((4, 2, 4))
        clima = y + 4
        mlp = np.ones((3, *y.shape)) * 2
        qnn = np.ones_like(mlp)
        boot = exp.bootstrap_pareado(mlp, qnn, y, clima, tiempos)
        self.assertEqual(boot["n_dias"], 3)
        self.assertEqual(boot["n_resamples"], 1000)
        np.testing.assert_array_equal(boot["ic95_media_semillas"], [0.0625, 0.0625])
        np.testing.assert_array_equal(boot["ic95_por_semilla"], [[0.0625, 0.0625]] * 3)


if __name__ == "__main__":
    unittest.main()
