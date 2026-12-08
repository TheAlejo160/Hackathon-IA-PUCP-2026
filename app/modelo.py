from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PESOS = ROOT / "models" / "cordillera.npz"
ENTRADAS = 47


def ventanas(x, tiempos):
    fechas = np.array(
        [f"{t[:4]}-{t[4:6]}-{t[6:8]}T{t[8:10]}" for t in tiempos],
        dtype="datetime64[h]",
    )
    posiciones = {fecha: i for i, fecha in enumerate(fechas)}
    indices = [[posiciones.get(fecha - np.timedelta64(delta, "h"), i)
                for delta in (2, 1, 0)] for i, fecha in enumerate(fechas)]
    return x[np.asarray(indices, dtype=int).reshape(-1, 3)]


def horas_utc(tiempos):
    return np.array([int(t[8:10]) for t in tiempos], dtype=int)


class Grilla:
    def __init__(self, static):
        self.lats, self.lons = static["wrf_lats"], static["wrf_lons"]
        self.forma = len(self.lats), len(self.lons)
        self.dem = static["dem"]
        lat, lon = np.meshgrid(self.lats, self.lons, indexing="ij")
        glat, glon = static["gfs_lats"], static["gfs_lons"]
        y = np.interp(lat.ravel(), glat[::-1], np.arange(len(glat))[::-1])
        x = np.interp(lon.ravel(), glon, np.arange(len(glon)))
        j = np.clip(x.astype(int), 0, len(glon) - 2)
        i = np.clip(y.astype(int), 0, len(glat) - 2)
        dx, dy = x - j, y - i
        base = i * len(glon) + j
        self.vecinos = np.stack([base, base + 1, base + len(glon), base + len(glon) + 1])
        self.coeficientes = np.stack([(1 - dy) * (1 - dx), (1 - dy) * dx,
                                     dy * (1 - dx), dy * dx]).astype(np.float32)
        offsets_y = np.array([-1, 1, 0, 0])[:, None, None]
        offsets_x = np.array([0, 0, -1, 1])[:, None, None]
        fila = np.clip(self.vecinos // len(glon) + offsets_y, 0, len(glat) - 1)
        columna = np.clip(self.vecinos % len(glon) + offsets_x, 0, len(glon) - 1)
        self.alrededor = fila * len(glon) + columna
        pendiente_y, pendiente_x = np.gradient(self.dem)
        terreno = np.stack([self.dem, pendiente_y, pendiente_x, lat, lon], axis=-1)
        terreno = terreno.reshape(-1, 5)
        self.terreno = (terreno - terreno.mean(0)) / terreno.std(0)

    def entradas(self, x, horas, estado, pixeles=slice(None)):
        normalizado = (x - estado["media"]) / estado["desv"]
        gfs = normalizado.transpose(0, 2, 3, 1, 4).reshape(len(x), -1, 12)
        return self.entradas_normalizadas(gfs, horas, estado, pixeles)

    def entradas_normalizadas(self, gfs, horas, estado, pixeles=slice(None), motor=np):
        pesos = self.coeficientes[:, pixeles]
        interp = sum(gfs[:, indices[pixeles]] * peso[:, None]
                     for indices, peso in zip(self.vecinos, pesos))
        actual = gfs[..., -4:]
        alrededores = [
            sum(actual[:, indices[pixeles]] * peso[:, None]
                for indices, peso in zip(direccion, pesos))
            for direccion in self.alrededor
        ]
        contexto = motor.concatenate([actual.mean(1), actual.std(1)], axis=-1)
        angulo = horas.astype(motor.float32) * np.float32(2 * np.pi / 24)
        ciclo = motor.stack([motor.sin(angulo), motor.cos(angulo)], axis=-1)
        clima = estado["clima"][horas][:, pixeles]
        comunes = (len(gfs), interp.shape[1])
        return motor.concatenate([
            interp,
            *alrededores,
            motor.broadcast_to(contexto[:, None], comunes + (8,)),
            motor.broadcast_to(ciclo[:, None], comunes + (2,)),
            motor.broadcast_to(self.terreno[pixeles], comunes + (5,)),
            (clima - estado["centro"]) / estado["esc_clima"],
        ], axis=-1)


def pasar_red(x, estado, maximo=np.maximum):
    x = maximo(x @ estado["w0"] + estado["b0"], 0)
    x = maximo(x @ estado["w1"] + estado["b1"], 0)
    return x @ estado["w2"] + estado["b2"]


def predecir_lote(grilla, estado, x, horas, pasar):
    entradas = grilla.entradas(x, horas, estado)
    y = estado["clima"][horas] + pasar(entradas) * estado["esc_error"]
    y[..., 0] = np.clip(y[..., 0], 0, 100)
    return y


class Modelo:
    def __init__(self, ruta=PESOS, motor="numpy"):
        self.ruta = Path(ruta)
        if self.ruta.suffix.lower() == ".json":
            # Manifiesto V14/V17: varios checkpoints verificados por SHA-256, solo NumPy.
            from app.modelo_v17 import ModeloV17

            with np.load(ROOT / "data" / "static.npz", allow_pickle=False) as archivo:
                self.grilla = Grilla(archivo)
            if motor != "numpy":
                print(f"V14/V17 se ejecuta con NumPy; se ignora --motor {motor}.", flush=True)
            self.estado = {}
            self.alternativo = ModeloV17.desde_manifiesto(self.ruta, self.grilla)
            self.id_modelo = self.alternativo.id_modelo  # misma caché que --modelo v17
            return
        with np.load(self.ruta, allow_pickle=False) as archivo:
            self.estado = dict(archivo)
        with np.load(ROOT / "data" / "static.npz", allow_pickle=False) as archivo:
            self.grilla = Grilla(archivo)
        self.alternativo = None
        if "reg_pca" in self.estado:
            from app.modelo_hibrido import ModeloHibrido

            self.alternativo = ModeloHibrido(self.grilla, self.estado, motor)
            return
        if "frecuencia" in self.estado:
            from app.modelo_fourier import ModeloFourier

            self.alternativo = ModeloFourier(self.estado, motor)
            return
        self.pasar = lambda x: pasar_red(x, self.estado)
        if motor == "mlx":
            import mlx.core as mx

            pesos = {clave: mx.array(self.estado[clave])
                     for clave in ("w0", "b0", "w1", "b1", "w2", "b2")}
            compilado = mx.compile(lambda x: pasar_red(x, pesos, mx.maximum))
            self.pasar = lambda x: np.array(compilado(mx.array(x)))

    def predecir(self, x, tiempos):
        if self.alternativo is not None:
            y = self.alternativo.predecir(x, tiempos)
        else:
            y = predecir_lote(self.grilla, self.estado, x, horas_utc(tiempos), self.pasar)
        return y.reshape(len(x), *self.grilla.forma, 4)
