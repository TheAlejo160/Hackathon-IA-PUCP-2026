"""Modelo v3: regresión regional y corrección espacial neuronal."""
from types import SimpleNamespace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from app.especialista import Especialista, distancia_normalizada
from app.modelo import Grilla, horas_utc, pasar_red

PESO_CNN = np.float32(0.25)
LAG = np.array([.4, .6, 1.], dtype=np.float32)


def rasgos_regionales(x):
    centrales = x[:, :, 2:14, 2:11]
    t = centrales[..., 1] - np.float32(273.15)
    vapor = np.log(np.maximum(centrales[..., 0] / 100, .06)) + 17.67 * t / (t + 243.5)
    rapidez = np.hypot(centrales[..., 2], centrales[..., 3])
    return np.concatenate((centrales, vapor[..., None], rapidez[..., None]), axis=-1)


def representar(x, media, escala, centro, pca):
    normal = (rasgos_regionales(x) - media) / escala
    return ((normal * LAG[None, :, None, None, None]).reshape(len(x), -1) - centro) @ pca


def afinidad_espacial(distancia):
    return .55 * np.exp(-.048 * distancia) + .45 * np.exp(-.16 * distancia)


def afinidad_horaria(angulo, horas_ref):
    return .6 + .4 * np.exp(np.cos(angulo - horas_ref) - 1)


def afinidad_horaria_selectiva(angulo, horas_ref):
    return .12 + .88 * np.exp(10 * (np.cos(angulo - horas_ref) - 1))


def afinidad(distancia, angulo, horas_ref):
    return afinidad_espacial(distancia) * afinidad_horaria(angulo, horas_ref)


def nucleo(z, angulo, referencias, normas, horas_ref, escala):
    return afinidad(distancia_normalizada(z, referencias, normas, escala), angulo, horas_ref)


def distancia_sector(global_, local, especializado):
    if especializado:
        return np.float32(.18) * global_ + np.float32(.82) * local
    return np.float32(.2) * global_ + np.float32(.8) * local


def convolucion_numpy(x, w, b, d):
    relleno = np.pad(x, ((0, 0), (d, d), (d, d), (0, 0)))
    parches = sliding_window_view(relleno, (2 * d + 1, 2 * d + 1), axis=(1, 2))
    parches = parches[..., ::d, ::d].transpose(0, 1, 2, 4, 5, 3)
    return parches.reshape(*x.shape[:3], -1) @ w.reshape(w.shape[0], -1).T + b


def interpolar_gfs(grilla, x):
    actual = x[:, 2].reshape(len(x), -1, 4)
    return sum(actual[:, indices] * peso[:, None]
               for indices, peso in zip(grilla.vecinos, grilla.coeficientes))


def atributos_expertos(g, x, h):
    f = interpolar_gfs(g, x)
    return np.stack((f[..., 0], f[..., 1], np.hypot(f[..., 2], f[..., 3]),
                     np.broadcast_to(g.dem.ravel(), f.shape[:2]),
                     np.broadcast_to(np.cos((h[:, None] - 18) * np.pi / 12), f.shape[:2])), axis=-1)


def corregir_viento_v(base, expertos, atributos, regla, *, mascara=None):
    col, umbral, a, peso_a, b, peso_b = regla.tolist()
    parte_a = peso_a * (expertos[..., int(a)] - base)
    if col < 0:
        return parte_a
    parte_b = peso_b * (expertos[..., int(b)] - base)
    if mascara is None:
        mascara = atributos[..., int(col)] <= umbral
    return np.where(mascara, parte_a, parte_b)


def separar_base(base, celdas):
    campos = base.reshape(len(base), celdas, 4)
    return tuple(campos[:, :, i:i + 2].reshape(len(base), -1).copy() for i in (0, 2))


class ModeloRegional:
    def __init__(self, grilla, estado):
        self.grilla = grilla
        self.regional = {k[4:]: v for k, v in estado.items() if k.startswith("reg_")}
        self.sectores = {k[5:]: v for k, v in estado.items() if k.startswith("zona_")}
        self.ancla = {k[6:]: v for k, v in estado.items() if k.startswith("ancla_")}
        self.especialista = Especialista(estado) if "sup_vectores" in estado else None
        self.horario = {k[5:]: v for k, v in estado.items() if k.startswith("hora_")}
        if self.sectores:
            self.referencias_sector = self.regional["referencias"] @ self.sectores["proyecciones"]
            self.normas_sector = np.sum(self.referencias_sector ** 2, axis=-1)
            reloj = np.arange(24, dtype=np.float32)[:, None] * np.float32(np.pi / 12)
            horas_ref = self.regional["horas_ref"]
            self.afinidades_hora = afinidad_horaria(reloj, horas_ref)
            if self.horario:
                self.afinidades_selectivas = afinidad_horaria_selectiva(reloj, horas_ref)
            if self.sectores["proyecciones"].ndim == 4:
                self.bases_sector = separar_base(self.regional["base"], grilla.dem.size)
                if self.ancla:
                    self.bases_ancladas = separar_base(self.ancla["base"], grilla.dem.size)
        self.claves = ("referencias", "normas", "horas_ref", "escala_dist")

    def predecir_regional(self, x, h):
        return self.predecir_campos_regionales(x, h)[0]

    def predecir_campos_regionales(self, x, h):
        estado = self.regional
        z = representar(x, *(estado[k] for k in ("media", "escala", "centro", "pca")))
        angulo = h.astype(np.float32)[:, None] * np.float32(np.pi / 12)
        anclado = especial = horario = None
        # El núcleo mantiene el mismo orden numérico que generó el CSV.
        if self.sectores:
            anomalia, anclado, especial, horario = self.predecir_sectores(z, angulo, horas=h)
        else:
            pesos = nucleo(z, angulo, *(estado[k] for k in self.claves))
            anomalia = (pesos @ estado["coeficientes"] @ estado["base"]).reshape(len(x), -1, 4)
        salida = estado["clima"][h] + anomalia * estado["esc_error"]
        salida[..., 0] = salida[..., 0].clip(0, 100)
        if anclado is not None or especial is not None or horario is not None:
            gfs = interpolar_gfs(self.grilla, x)
        if anclado is not None:
            anclado = self.ancla["clima"][h] + anclado * self.ancla["esc_error"] + (gfs - self.ancla["clima_gfs"][h])
            anclado[..., 0] = anclado[..., 0].clip(0, 100)
        if especial is not None:
            especial = self.especialista.reconstruir(especial, h, gfs)
        if horario is not None:
            horario = (self.horario["clima"][h] + (gfs - self.ancla["clima_gfs"][h])) + horario
            horario[..., 0] = horario[..., 0].clip(0, 100)
        return salida, anclado, especial, horario

    def predecir_sectores(self, z, angulo, *, horas=None):
        estado = self.regional
        sectores = self.sectores
        global_ = distancia_normalizada(z, estado["referencias"], estado["normas"], estado["escala_dist"])
        horaria = (self.afinidades_hora[horas] if horas is not None
                   else afinidad_horaria(angulo, estado["horas_ref"]))
        salida = np.zeros((len(z), self.grilla.dem.size, 4), dtype=np.float32)
        anclada = np.zeros_like(salida) if self.ancla else None
        horario = np.zeros_like(salida) if self.horario else None
        if horario is not None:
            fase = (self.afinidades_selectivas[horas] if horas is not None
                    else afinidad_horaria_selectiva(angulo, estado["horas_ref"]))
        especial = None
        if self.especialista is not None and (not self.horario or self.horario["confianza"] > 0):
            especial = np.zeros_like(salida)
            supervisadas = self.especialista.distancias(z)
            fraccion = self.especialista.estado["fraccion"]
        especializado = sectores["proyecciones"].ndim == 4
        if especializado:
            for i, proyecciones in enumerate(sectores["proyecciones"]):
                for j, canales in enumerate((slice(0, 2), slice(2, 4))):
                    local = distancia_normalizada(z @ proyecciones[j], self.referencias_sector[i, j],
                                                  self.normas_sector[i, j], sectores["escalas"][i, j])
                    d = distancia_sector(global_, local, especializado=True)
                    cercania = afinidad_espacial(d)
                    pesos = cercania * horaria
                    mezcla = sectores["mezcla"][i, None, :, None]
                    mapa = pesos @ sectores["coeficientes"][i, j] @ self.bases_sector[j]
                    salida[..., canales] += mapa.reshape(len(z), -1, 2) * mezcla
                    if anclada is not None:
                        mapa = pesos @ self.ancla["coeficientes"][i, j] @ self.bases_ancladas[j]
                        anclada[..., canales] += mapa.reshape(len(z), -1, 2) * mezcla
                    if especial is not None:
                        ds = (1 - fraccion) * d + fraccion * supervisadas[j]
                        pesos_especial = afinidad_espacial(ds) * horaria
                        especial[..., canales] += self.especialista.recuperar(pesos_especial, i, j) * mezcla
                    if horario is not None:
                        mapa = (cercania * fase) @ self.horario["coeficientes"][i, j] @ self.horario["base"][j]
                        horario[..., 2 * j + 1] += mapa * mezcla[..., 0]
        else:
            for i, p in enumerate(sectores["proyecciones"]):
                local = distancia_normalizada(z @ p, self.referencias_sector[i],
                                              self.normas_sector[i], sectores["escalas"][i])
                d = distancia_sector(global_, local, especializado=False)
                pesos = afinidad_espacial(d) * horaria
                mapa = (pesos @ sectores["coeficientes"][i] @ estado["base"]).reshape(salida.shape)
                salida += mapa * sectores["mezcla"][i, None, :, None]
        return salida, anclada, especial, horario


class ModeloHibrido(ModeloRegional):
    def __init__(self, grilla, estado, motor):
        super().__init__(grilla, estado)
        self.espacial = {k[4:]: v for k, v in estado.items() if k.startswith("cnn_")}
        self.motor = np
        self.conv = convolucion_numpy
        if motor == "mlx":
            import mlx.core as mx

            self.motor = mx
            self.conv = lambda x, w, b, d: mx.conv2d(x, w, padding=d, dilation=d) + b
        self.conv_pesos = [(self.motor.array(self.espacial[f"enc{i}"]),
                            self.motor.array(self.espacial[f"bias{i}"]))
                           for i in range(3)]
        self.dec = {f"{k}{i}": self.motor.array(self.espacial[f"{k}{i}"])
                    for i in range(3) for k in ("w", "b")}
        self.pasar_espacial_mlx = self.compilar_espacial_mlx() if motor == "mlx" else None

        self.regla_viento_v = estado.get("v11_regla_v")
        self.sesgo_temperatura = estado.get("v11_sesgo_t")
        self.mascara_viento_v = None
        if self.regla_viento_v is not None and (self.especialista is None or self.horario.get("confianza") != 1):
            raise ValueError("El selector de viento requiere los expertos de v10 con confianza completa.")
        if self.regla_viento_v is not None and self.regla_viento_v[0] == 3:
            self.mascara_viento_v = grilla.dem.ravel() <= self.regla_viento_v[1]
        self.corrector = None
        if "corr_coeficientes" in estado:
            from app.calibracion import Corrector

            self.corrector = Corrector(grilla, estado, motor)

    def codificar(self, codigo):
        n, filas, cols, _ = codigo.shape
        for (w, b), d in zip(self.conv_pesos, (1, 2, 1)):
            codigo = self.motor.maximum(self.conv(codigo, w, b, d), 0)
        return codigo.reshape(n, filas * cols, -1)

    def compilar_espacial_mlx(self):
        mx = self.motor
        vecinos = tuple(mx.array(indices) for indices in self.grilla.vecinos)
        coeficientes = mx.array(self.grilla.coeficientes)
        pesos = tuple(peso[:, None] for peso in coeficientes)
        grilla = SimpleNamespace(vecinos=vecinos, coeficientes=coeficientes,
                                 alrededor=tuple(tuple(map(mx.array, d)) for d in self.grilla.alrededor),
                                 terreno=mx.array(self.grilla.terreno))
        estado = {k: mx.array(self.espacial[k]) for k in ("clima", "centro", "esc_clima", "media", "desv")}
        celda = mx.array(self.espacial["celdas"])

        @mx.compile
        def inferir(temporal, horas):
            n, _, filas, cols, _ = temporal.shape
            escala = (temporal - estado["media"]) / estado["desv"]
            codigo = escala.transpose(0, 2, 3, 1, 4).reshape(n, filas, cols, 12)
            entradas = Grilla.entradas_normalizadas(grilla, codigo.reshape(n, -1, 12), horas, estado, motor=mx)
            cod = self.codificar(codigo)
            local = sum(cod[:, indices] * peso for indices, peso in zip(vecinos, pesos))
            contexto = mx.broadcast_to(cod.mean(1, keepdims=True), local.shape)
            estatica = mx.broadcast_to(celda, (*local.shape[:2], celda.shape[1]))
            entrada = mx.concatenate((entradas, local, contexto, estatica), axis=-1)
            return pasar_red(entrada, self.dec, mx.maximum)

        return inferir

    def predecir_espacial(self, x, h):
        estado, g = self.espacial, self.grilla
        if self.pasar_espacial_mlx is not None:
            mx = self.motor
            anomalia = np.array(self.pasar_espacial_mlx(mx.array(x), mx.array(h)))
        else:
            n, _, filas, cols, _ = x.shape
            escala = (x - estado["media"]) / estado["desv"]
            codigo = escala.transpose(0, 2, 3, 1, 4).reshape(n, filas, cols, 12)
            entradas = g.entradas(x, h, estado)
            cod = self.codificar(codigo)
            local = (cod[:, g.vecinos] * g.coeficientes[..., None]).sum(1)
            contexto = np.broadcast_to(cod.mean(1, keepdims=True), local.shape)
            celda = np.broadcast_to(estado["celdas"], (*local.shape[:2], estado["celdas"].shape[1]))
            entrada = np.concatenate((entradas, local, contexto, celda), axis=-1)
            anomalia = pasar_red(entrada, self.dec)
        salida = estado["clima"][h] + anomalia * estado["esc_error"]
        salida[..., 0] = salida[..., 0].clip(0, 100)
        return salida

    def predecir(self, x, tiempos):
        h = horas_utc(tiempos)
        resultados = []
        for i in range(0, len(h), 24):
            lote, horas = x[i:i + 24], h[i:i + 24]
            regional, anclado, especial, horario = self.predecir_campos_regionales(lote, horas)
            espacial = self.predecir_espacial(lote, horas)
            combinado = regional + PESO_CNN * (espacial - regional)
            if self.corrector is not None:
                combinado = self.corrector.aplicar(lote, horas, regional, combinado)
            if anclado is not None:
                combinado += self.ancla["peso"] * (anclado - regional)
                combinado[..., 0] = combinado[..., 0].clip(0, 100)
            if self.regla_viento_v is not None:
                viento_v8 = combinado[..., 3].copy()
            if especial is not None:
                peso = self.especialista.estado["peso"] * self.horario.get("confianza", np.float32(1))
                combinado += peso * (especial - combinado)
                combinado[..., 0] = combinado[..., 0].clip(0, 100)
                if self.regla_viento_v is not None:
                    viento_v9 = combinado[..., 3].copy()
            if horario is not None:
                combinado += self.horario["peso"] * (horario - combinado)
                combinado[..., 0] = combinado[..., 0].clip(0, 100)
            if self.regla_viento_v is not None:
                expertos = np.stack((viento_v8, viento_v9, horario[..., 3]), axis=-1)
                atributos = None
                if self.mascara_viento_v is None and self.regla_viento_v[0] >= 0:
                    atributos = atributos_expertos(self.grilla, lote, horas)
                combinado[..., 3] += corregir_viento_v(combinado[..., 3], expertos, atributos,
                                                       self.regla_viento_v, mascara=self.mascara_viento_v)
            if self.sesgo_temperatura is not None:
                combinado[..., 1] += self.sesgo_temperatura
            resultados.append(combinado)
        return np.concatenate(resultados)
