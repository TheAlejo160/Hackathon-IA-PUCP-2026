import unittest
import numpy as np
from train.experimento_v19_residuo import indices_oof


class TestOOF(unittest.TestCase):
    def test_corte_y_fechas_posteriores_excluidos(self):
        tiempos = np.array(['2024061523', '2024061600', '2024061620', '2024062300'])
        indices = indices_oof(tiempos, [True, True, True, True], '2024061600')
        np.testing.assert_array_equal(indices, [0])

    def test_solo_mapas_disponibles_y_formas_validas(self):
        tiempos = np.array(['2024050100', '2024050200'])
        np.testing.assert_array_equal(indices_oof(tiempos, [False, True], '2024050300'), [1])
        with self.assertRaises(ValueError):
            indices_oof(tiempos, [True], '2024050300')


if __name__ == '__main__':
    unittest.main()
