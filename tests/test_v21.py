import unittest
from unittest.mock import patch
import numpy as np
from train import experimento_v21 as v21


class TestV21(unittest.TestCase):
    def test_gradiente_norte_positivo(self):
        campo = np.zeros((1, 3, 2, 2, 4), dtype=np.float32)
        campo[:, :, 0] = 2
        campo[:, :, 1] = 1
        norte, sur = campo[:, 2, 0, 0], campo[:, 2, 1, 0]
        with patch.object(v21, 'interpolar_paso', return_value=norte), \
             patch.object(v21.v17, 'interpolar_alrededor', return_value=[norte, sur, norte, sur]):
            _, ns, _ = v21.preparar_gfs(None, campo)
        self.assertTrue(np.all(ns > 0))

    def test_gate_exige_todos_los_tramos_y_guardrails(self):
        base = {'rmse': dict.fromkeys(v21.CANALES, 1.)}
        fila = {'v17': base, 'variantes': {'x': {'delta': .00031, 'metricas': base}}}
        self.assertTrue(v21.resumen([fila] * 12, 'x')['aceptado'])
        self.assertFalse(v21.resumen([fila] * 11, 'x')['aceptado'])
