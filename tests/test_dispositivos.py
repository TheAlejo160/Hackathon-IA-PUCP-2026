import os
import unittest
from unittest.mock import patch

import torch

from train.cnn_regional import descripcion_dispositivo, dispositivo_entrenamiento, preparar_entrenamiento


class DispositivoEntrenamientoTest(unittest.TestCase):
    def test_auto_prioriza_cuda_rocm_antes_de_mps(self):
        with (
            patch.dict(os.environ, {"CORDILLERA_TORCH_DEVICE": "auto"}),
            patch("train.cnn_regional.torch.cuda.is_available", return_value=True),
            patch("train.cnn_regional.torch.backends.mps.is_available", return_value=True),
            patch("train.cnn_regional.descripcion_dispositivo", return_value="GPU"),
        ):
            self.assertEqual(dispositivo_entrenamiento(), torch.device("cuda"))

    def test_auto_usa_mps_si_no_hay_cuda(self):
        with (
            patch.dict(os.environ, {"CORDILLERA_TORCH_DEVICE": "auto"}),
            patch("train.cnn_regional.torch.cuda.is_available", return_value=False),
            patch("train.cnn_regional.torch.backends.mps.is_available", return_value=True),
            patch("train.cnn_regional.descripcion_dispositivo", return_value="Apple GPU"),
        ):
            self.assertEqual(dispositivo_entrenamiento(), torch.device("mps"))

    def test_auto_recurre_a_cpu_sin_acelerador(self):
        with (
            patch.dict(os.environ, {"CORDILLERA_TORCH_DEVICE": "auto"}),
            patch("train.cnn_regional.torch.cuda.is_available", return_value=False),
            patch("train.cnn_regional.torch.backends.mps.is_available", return_value=False),
            patch("train.cnn_regional.descripcion_dispositivo", return_value="CPU"),
        ):
            self.assertEqual(dispositivo_entrenamiento(), torch.device("cpu"))

    def test_mps_usa_determinismo_con_advertencias(self):
        with (
            patch("train.cnn_regional._MPS_AVISO_DETERMINISMO", False),
            patch("train.cnn_regional.torch.use_deterministic_algorithms") as configurar,
            self.assertWarns(RuntimeWarning),
        ):
            preparar_entrenamiento(torch.device("mps"), 123)

        configurar.assert_called_once_with(True, warn_only=True)

    def test_descripcion_cpu_no_depende_de_sysconf(self):
        with patch("train.cnn_regional.os.sysconf", side_effect=AttributeError):
            self.assertEqual(
                descripcion_dispositivo(torch.device("cpu")),
                "CPU · memoria RAM gestionada por el sistema",
            )


if __name__ == "__main__":
    unittest.main()
