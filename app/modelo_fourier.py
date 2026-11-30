"""Pronóstico de anomalías WRF mediante regresión con características de Fourier."""
import numpy as np

from app.modelo import horas_utc

PESOS_HORA = np.array([0.35, 0.6, 1.0], dtype=np.float32)


def entradas(x, horas, clima_gfs, escala):
    h = (horas[:, None] - np.arange(2, -1, -1)) % 24
    anomalia = (x - clima_gfs[h]) / escala
    anomalia *= PESOS_HORA[None, :, None, None, None]
    anomalia[:, :, 2:14, 2:11] *= 2
    return anomalia.reshape(len(x), -1)


def caracteristicas(x, horas, centro, proyeccion, frecuencia, motor=np):
    angulo = horas.astype(np.float32) * np.float32(np.pi / 12)
    hora = np.float32(0.55) * np.stack([np.sin(angulo), np.cos(angulo)], axis=1)
    base = motor.concatenate(((motor.array(x) - centro) @ proyeccion, motor.array(hora)), axis=1)
    fase = base @ frecuencia
    return motor.concatenate((motor.cos(fase), motor.sin(fase)), axis=1) / np.float32(
        np.sqrt(frecuencia.shape[1])
    )


class ModeloFourier:
    def __init__(self, estado, motor="numpy"):
        if motor == "mlx":
            import mlx.core as mx
            self.motor = mx
        else:
            self.motor = np
        self.clima = estado["clima"]
        self.clima_gfs = estado["clima_gfs"]
        self.escala_gfs = estado["escala_gfs"]
        self.escala = estado["escala"]
        self.parametros = [self.motor.array(estado[k]) for k in ("centro", "proyeccion", "frecuencia")]
        self.coeficientes = self.motor.array(estado["coeficientes"])
        self.base = self.motor.array(estado["base"])

    def predecir(self, x, tiempos):
        horas = horas_utc(tiempos)
        local = entradas(x, horas, self.clima_gfs, self.escala_gfs)
        matriz = caracteristicas(local, horas, *self.parametros, motor=self.motor)
        anomalia = np.array(matriz @ self.coeficientes @ self.base).reshape(len(x), -1, 4)
        salida = self.clima[horas] + anomalia * self.escala
        salida[..., 0] = salida[..., 0].clip(0, 100)
        return salida
