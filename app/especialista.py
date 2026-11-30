"""Especialista regional con una métrica aprendida de los objetivos WRF."""
import numpy as np


def distancia_normalizada(z, referencias, normas, escala):
    distancia = np.sum(z * z, axis=1)[:, None] + normas - 2 * (z @ referencias.T)
    return np.maximum(distancia, 0) / escala


class Especialista:
    def __init__(self, estado):
        self.estado = {k[4:]: v for k, v in estado.items() if k.startswith("sup_")}
        self.normas = (self.estado["vectores"] ** 2).sum(-1)
        self.clima_gfs = estado["ancla_clima_gfs"]
        self.esc_error = estado["reg_esc_error"]

    def distancias(self, z):
        e = self.estado
        reducido = ((z - e["media"][:, None]) / e["escala"][:, None]) @ e["proyeccion"]
        return tuple(distancia_normalizada(reducido[j], e["vectores"][j], self.normas[j], e["distancia"][j])
                     for j in range(len(reducido)))

    def recuperar(self, pesos, sector, grupo):
        e = self.estado
        return (pesos @ e["coeficientes"][sector, grupo] @ e["base"][grupo]).reshape(len(pesos), -1, 2)

    def reconstruir(self, correccion, h, gfs):
        e = self.estado
        pred = e["clima"][h] + correccion * self.esc_error + (gfs - self.clima_gfs[h])
        pred[..., 0] = pred[..., 0].clip(0, 100)
        return pred
