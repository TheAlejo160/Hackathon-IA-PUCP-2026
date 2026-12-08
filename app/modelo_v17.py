"""Inferencia NumPy del candidato V17 MPS para el visor."""
from hashlib import file_digest, sha256

import numpy as np

from app.calibracion import describir_relieve
from app.modelo import ROOT, Grilla, horas_utc
from app.modelo_hibrido import ModeloHibrido

PESOS_V14 = ROOT / "salidas" / "candidato_v14_mps" / "cordillera_v14.npz"
CORRECCION_V17 = ROOT / "salidas" / "candidato_v17_mps" / "correccion_v17.npz"
PESOS_V11 = ROOT / "models" / "cordillera_v11.npz"
PESOS_V10 = ROOT / "models" / "cordillera_v10.npz"
ESTATICOS = ROOT / "data" / "static.npz"


class ModeloV17:
    def __init__(self, pesos_v14=PESOS_V14, correccion_v17=CORRECCION_V17):
        # Los módulos compartidos con el exportador cargan dependencias de entrenamiento.
        from train.experimento_v15 import validar_pesos_v14
        from train.experimento_v17 import _cargar_estado

        huellas = []
        for ruta in (pesos_v14, PESOS_V10, PESOS_V11, correccion_v17, ESTATICOS):
            with ruta.open("rb") as archivo:
                huellas.append(file_digest(archivo, "sha256").digest())
        self.id_modelo = sha256(b"v17" + b"".join(huellas)).hexdigest()
        self.h0, self.rff = _cargar_estado(correccion_v17, huellas[0].hex(), huellas[1].hex())

        with np.load(ESTATICOS, allow_pickle=False) as archivo:
            self.grilla = Grilla(archivo)
        self.terreno = describir_relieve(self.grilla)
        with np.load(pesos_v14, allow_pickle=False) as archivo:
            self.estado_v14 = dict(archivo)
        validar_pesos_v14(self.estado_v14)
        with np.load(PESOS_V11, allow_pickle=False) as archivo:
            self.v11 = ModeloHibrido(self.grilla, dict(archivo), "numpy")
        with np.load(PESOS_V10, allow_pickle=False) as archivo:
            self.estado_v10 = dict(archivo)

    def predecir(self, x, tiempos):
        from train.entrenar_v13 import predecir_u2_numpy, predecir_u3_numpy, predecir_u4_numpy
        from train.entrenar_v14 import predecir_m1_numpy, predecir_u5_numpy
        from train.experimento_v17 import (
            ALPHA_RFF, ESCALAS, PESO_H0, PESO_U5_H0,
            _predecir_expertos_v10, interpolar_paso, predecir_h0, predecir_rff, preparar_gfs,
        )

        h = horas_utc(tiempos)
        grilla, estado = self.grilla, self.estado_v14
        base = self.v11.predecir(x, tiempos)
        u5 = predecir_u5_numpy(grilla, estado, x, h)
        ramas = (
            ("u2", predecir_u2_numpy(grilla, estado, x, h)),
            ("u3", predecir_u3_numpy(grilla, estado, x, h)),
            ("u4", predecir_u4_numpy(grilla, estado, x, h)),
            ("u5", u5),
            ("m1", predecir_m1_numpy(grilla, estado, x, h)),
        )
        # Mantiene el orden de suma del exportador V14.
        pred = base.copy()
        for nombre, rama in ramas:
            pred += estado[f"v14_peso_{nombre}"] * (rama - base)
        pred[..., 0] = pred[..., 0].clip(0, 100)

        gfs, grad_ns, grad_ew = preparar_gfs(grilla, x)
        h0 = np.flatnonzero(h == 0)
        if h0.size:
            pred[h0] = PESO_H0 * predecir_h0(h0, gfs, grad_ns, grad_ew, self.h0) + PESO_U5_H0 * u5[h0]
        resto = np.flatnonzero(h != 0)
        if resto.size:
            tendencia = gfs - interpolar_paso(grilla, x[:, 0])
            pred_v10, expertos = _predecir_expertos_v10(grilla, self.estado_v10, x, h, tiempos)
            residual = predecir_rff(
                resto, h, self.terreno, gfs, grad_ns, grad_ew, tendencia, pred_v10, expertos, self.rff,
            )
            pred[resto] += ALPHA_RFF * residual.clip(-1.5 * ESCALAS, 1.5 * ESCALAS)
        pred[..., 0] = pred[..., 0].clip(0, 100)
        return pred.reshape(len(x), *grilla.forma, 4)
