"""Corrección acotada a partir de errores observados por celda y hora."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ESCALA = np.array([10., 1., 2., 2.], dtype=np.float32)
LIMITE = np.array([20., 2.5, 4., 4.], dtype=np.float32)
PESO_CORRECCION = np.float32(.25)


def describir_relieve(g):
    dem = g.dem
    desniveles = []
    for radio in (1, 3, 6):
        lado = 2 * radio + 1
        alrededor = sliding_window_view(np.pad(dem, radio, mode="edge"), (lado, lado))
        desniveles.append(dem - alrededor.mean((-1, -2)))
    relieve = np.stack(desniveles, axis=-1).reshape(dem.size, -1) / 200
    return np.concatenate((g.terreno, relieve), axis=-1).astype(np.float32)


def rasgos(g, entorno, x, horas, pred, puntos=slice(None)):
    n = len(horas)
    p = pred[:, puntos]
    gfs = x.transpose(0, 2, 3, 1, 4).reshape(n, -1, 12)
    idx = g.vecinos[:, puntos]
    interpolado = sum(gfs[:, indices] * peso[:, None]
                      for indices, peso in zip(idx, g.coeficientes[:, puntos])).reshape(n, -1, 3, 4)
    local = interpolado[:, :, 2]
    centro = np.array([50, 280, 0, 0], dtype=np.float32)
    escala = np.array([25, 8, 4, 4], dtype=np.float32)
    c = p[..., 1] - np.float32(273.15)
    cg = local[..., 1] - np.float32(273.15)
    vapor = np.log(p[..., 0].clip(2, 100) / 100) + 17.67 * c / (c + 243.5)
    vapor_g = np.log(local[..., 0].clip(2, 100) / 100) + 17.67 * cg / (cg + 243.5)
    deriva = (interpolado[:, :, 2] - interpolado[:, :, 0]) / escala
    flujo = np.hypot(local[..., 2], local[..., 3])
    terreno = entorno[puntos]
    ladera = (local[..., 2] * terreno[:, 2] + local[..., 3] * terreno[:, 1]) / 5
    angulo = horas.astype(np.float32) * np.float32(np.pi / 12)
    ciclos = np.stack((np.sin(angulo), np.cos(angulo), np.sin(2 * angulo), np.cos(2 * angulo)), axis=-1)
    forma = p.shape[:2]
    y = pred.reshape(n, *g.forma, 4)
    gy, gx = np.gradient(y, axis=(1, 2))
    grad = np.hypot(gy, gx).reshape(n, -1, 4)[:, puntos] / ESCALA
    extremos = np.stack((vapor, vapor_g, vapor - vapor_g, flujo / 4, ladera, p[..., 0] >= 90), axis=-1)
    partes = [(p - centro) / escala, (local - centro) / escala, (p - local) / escala, deriva, extremos,
              grad, np.broadcast_to(ciclos[:, None], forma + (4,)),
              np.broadcast_to(terreno[None], forma + (terreno.shape[1],))]
    return np.concatenate(partes, axis=-1).astype(np.float32)


def transformar(x, media, desv, proyeccion, motor=np):
    z = motor.clip((x - media) / desv, -7, 7)
    a = z @ proyeccion
    return motor.concatenate((motor.ones((len(z), 1), dtype=motor.float32), z * .35,
                              motor.cos(a), motor.sin(a)), axis=1)


class Corrector:
    def __init__(self, grilla, estado, motor="numpy"):
        self.grilla = grilla
        self.relieve = describir_relieve(grilla)
        self.media = estado["corr_media"]
        self.desv = estado["corr_desv"]
        self.proyeccion = estado["corr_proyeccion"]
        self.coeficientes = estado["corr_coeficientes"]
        self.predecir = self.predecir_numpy
        if motor == "mlx":
            import mlx.core as mx

            media, desv, proyeccion, coeficientes = map(mx.array, (
                self.media, self.desv, self.proyeccion, self.coeficientes,
            ))

            @mx.compile
            def corregir(entradas):
                return transformar(entradas, media, desv, proyeccion, mx) @ coeficientes

            self.predecir = lambda entradas: np.array(corregir(mx.array(entradas)))

    def predecir_numpy(self, entradas):
        # Limita las matrices de senos y cosenos al tamaño de un mapa.
        salida = np.empty((len(entradas), self.coeficientes.shape[1]),
                          dtype=np.result_type(entradas, self.coeficientes))
        for inicio in range(0, len(entradas), self.grilla.dem.size):
            lote = slice(inicio, inicio + self.grilla.dem.size)
            phi = transformar(entradas[lote], self.media, self.desv, self.proyeccion)
            salida[lote] = phi @ self.coeficientes
        return salida

    def aplicar(self, x, h, regional, combinado):
        local = rasgos(self.grilla, self.relieve, x, h, regional)
        residuo = self.predecir(local.reshape(-1, local.shape[-1])).reshape(combinado.shape) * ESCALA
        salida = combinado + PESO_CORRECCION * residuo.clip(-LIMITE, LIMITE)
        salida[..., 0] = salida[..., 0].clip(0, 100)
        return salida
