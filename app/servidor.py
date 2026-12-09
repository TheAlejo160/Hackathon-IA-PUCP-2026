import argparse
import hashlib
import json
import operator
import tempfile
import time
from datetime import datetime, timezone
from dataclasses import dataclass
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Condition, Thread
from urllib.parse import parse_qs, urlsplit

import numpy as np
import requests

from app.consultas import HORAS_GFS, LIMA, UNIDADES, contexto_de, interpretar, intervalo, planificar
from app.gfs_forecast import get_gfs_forecast
from app.modelo import Modelo, PESOS, ROOT, ventanas

WEB = ROOT / "app" / "web"
CACHE = ROOT / "data" / "pronostico_cache.npz"
TTL = 3600
TITULOS = {
    "temperatura": ("Temperatura mínima", "Temperatura máxima", "Temperatura promedio", "Temperatura horaria"),
    "viento": ("Viento mínimo a 10 m", "Viento máximo a 10 m", "Viento promedio a 10 m", "Viento horario a 10 m"),
    "humedad": ("Humedad mínima a 2 m", "Humedad máxima a 2 m", "Humedad promedio a 2 m", "Humedad horaria a 2 m"),
}


def tema_de(pregunta):
    return tema_compatible(interpretar(pregunta))


def tema_compatible(consulta):
    if consulta.helada:
        return "helada"
    if consulta.variable == "temperatura" and consulta.operaciones[0] == "max":
        return "calor"
    return consulta.variable


@dataclass(eq=False, frozen=True)
class Ciclo:
    valores: np.ndarray
    tiempos: np.ndarray
    actualizado: float
    horizonte: int = HORAS_GFS

    @lru_cache(maxsize=6)
    def serie(self, variable):
        if variable == "viento":
            return np.hypot(self.valores[..., 2], self.valores[..., 3]) * 3.6
        if variable == "humedad":
            return self.valores[..., 0]
        return self.valores[..., 1] - 273.15

    @lru_cache(maxsize=48)
    def reducir(self, variable, operacion, inicio, fin):
        serie = self.serie(variable)[inicio:fin]
        indices = None
        if operacion == "media":
            mapa = serie.mean(axis=0, dtype=np.float64)
        elif operacion == "hora":
            mapa = serie[0]
        else:
            indices = serie.argmin(0) if operacion == "min" else serie.argmax(0)
            mapa = np.take_along_axis(serie, indices[None], axis=0)[0]
        return indices, mapa.astype(float).round(1).tolist()


class Pronostico:
    def __init__(self, modelo, ruta=CACHE):
        self.modelo = modelo
        ruta_pesos = getattr(modelo, "ruta", PESOS)
        self.id_modelo = getattr(modelo, "id_modelo", None)
        cache_por_modelo = self.id_modelo is not None or ruta_pesos != PESOS
        if self.id_modelo is None:
            self.id_modelo = hashlib.sha256(ruta_pesos.read_bytes()).hexdigest()
        self.ruta = ruta
        if ruta == CACHE and cache_por_modelo:
            self.ruta = ruta.with_name(f"pronostico_{self.id_modelo[:12]}.npz")
        ruta = self.ruta
        self.condicion = Condition()
        self.cargando = False
        self.proximo_intento = 0
        self.ciclo = None
        try:
            with np.load(ruta, allow_pickle=False) as archivo:
                valores, tiempos = archivo["y"], archivo["t"]
                if (archivo["modelo"].item() == self.id_modelo and len(tiempos)
                    and valores.shape == (len(tiempos), *modelo.grilla.forma, 4)
                    and np.isfinite(valores).all() and np.all(tiempos[:-1] < tiempos[1:])):
                    horizonte = int(archivo["horizonte"]) if "horizonte" in archivo else 24
                    self.ciclo = Ciclo(valores, tiempos, archivo["actualizado"].item(), horizonte)
        except (OSError, KeyError, ValueError):
            pass

    def guardar(self, ciclo):
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.ruta.parent, suffix=".npz", delete=False) as f:
            temporal = self.ruta.parent / f.name
        try:
            np.savez_compressed(temporal, y=ciclo.valores, t=ciclo.tiempos,
                                modelo=self.id_modelo, actualizado=ciclo.actualizado, horizonte=ciclo.horizonte)
            temporal.replace(self.ruta)
        finally:
            temporal.unlink(missing_ok=True)

    def descargar(self):
        try:
            x, tiempos = get_gfs_forecast(forecast_hours=HORAS_GFS, retries=1)
            hora = datetime.fromtimestamp(time.time(), timezone.utc).strftime("%Y%m%d%H")
            futuro = tiempos >= hora
            if not futuro.any():
                raise RuntimeError("El GFS recibido no cubre horas vigentes.")
            y = self.modelo.predecir(ventanas(x, tiempos)[futuro], tiempos[futuro])
            if not np.isfinite(y).all():
                raise RuntimeError("El cálculo devolvió valores incompletos.")
            ciclo = Ciclo(y, tiempos[futuro], time.time())
            try:
                self.guardar(ciclo)
            except OSError as error:
                print(f"No se guardó el pronóstico en disco: {error}", flush=True)
            with self.condicion:
                self.ciclo = ciclo
        except (requests.RequestException, OSError, KeyError, ValueError, RuntimeError) as error:
            print(f"No se actualizó el GFS: {error}", flush=True)
        finally:
            with self.condicion:
                self.proximo_intento = time.time() + 120
                self.cargando = False
                self.condicion.notify_all()

    def obtener(self):
        with self.condicion:
            espero = False
            while True:
                ahora = time.time()
                hora = datetime.fromtimestamp(ahora, timezone.utc).strftime("%Y%m%d%H")
                usable = self.ciclo is not None and self.ciclo.tiempos[-1] >= hora
                if usable and self.ciclo.horizonte >= HORAS_GFS and ahora - self.ciclo.actualizado < TTL:
                    return self.ciclo, "actualizado" if espero else "caché"
                if not self.cargando and ahora >= self.proximo_intento:
                    self.cargando = True
                    Thread(target=self.descargar, daemon=True).start()
                if usable:
                    return self.ciclo, "actualizando" if self.cargando else "caché sin actualizar"
                if not self.cargando:
                    raise RuntimeError("Open-Meteo aún no entregó un pronóstico. Vuelve a intentar en dos minutos.")
                self.condicion.wait()
                espero = True

    @staticmethod
    def version(ciclo, origen):
        estado = origen if origen in ("actualizando", "caché sin actualizar") else "vigente"
        return f"{ciclo.actualizado:.6f}/{int(time.time() // 3600)}/{estado}"

    def esperar_cambio(self, version, segundos=25):
        with self.condicion:
            ciclo, origen = self.obtener()
            if self.version(ciclo, origen) == version:
                self.condicion.wait(timeout=min(segundos, 3600 - time.time() % 3600))
                ciclo, origen = self.obtener()
            return self.version(ciclo, origen) != version

    def consultar(self, lat, lon, pregunta, contexto=None):
        g = self.modelo.grilla
        redondeo = 0.00005
        if not (float(g.lats[0]) - redondeo <= lat <= float(g.lats[-1]) + redondeo
                and float(g.lons[0]) - redondeo <= lon <= float(g.lons[-1]) + redondeo):
            raise ValueError("Elige un punto dentro de la cobertura del mapa.")
        fila = int(np.argmin(np.abs(g.lats - lat)))
        columna = int(np.argmin(np.abs(g.lons - lon)))
        plan = planificar(pregunta, contexto)
        ciclo, origen = self.obtener()
        ahora = time.time()
        principal, *otros = (self.responder(ciclo, ahora, fila, columna, consulta) for consulta in plan)
        campos = [{"unidad": d["unidad"], "tiempos": d["tiempos"], "resultados": d["resultados"]} for d in otros]
        return {**principal, "otros_campos": campos, "hoy_lima": datetime.fromtimestamp(ahora, LIMA).date().isoformat(),
                "actualizado": ciclo.actualizado, "origen": origen, "version": self.version(ciclo, origen)}

    def priorizar_helada(self, ciclo, a, b):
        serie = ciclo.serie("temperatura")[a:b]
        cruces = serie < 0
        primera = cruces.argmax(axis=0)
        minima = serie.min(axis=0)
        duracion = cruces.sum(axis=0)
        filas, columnas = np.nonzero(duracion)
        orden = np.lexsort((minima[filas, columnas], primera[filas, columnas]))
        g = self.modelo.grilla
        return [
            {"fila": int(f), "columna": int(c), "inicio": str(ciclo.tiempos[a + primera[f, c]]),
             "minima": round(float(minima[f, c]), 1), "horas": int(duracion[f, c]),
             "altitud": round(float(g.dem[f, c]))}
            for f, c in zip(filas[orden[:5]], columnas[orden[:5]])
        ]

    def responder(self, ciclo, ahora, fila, columna, consulta):
        g = self.modelo.grilla
        a, b = intervalo(consulta, ciclo.tiempos, ahora)
        hora_actual = datetime.fromtimestamp(ahora, timezone.utc).strftime("%Y%m%d%H")
        disponibles = ciclo.tiempos[int(ciclo.tiempos.searchsorted(hora_actual)):].tolist()
        tiempos = ciclo.tiempos[a:b].tolist()
        variable = consulta.variable
        if consulta.regional:
            op = consulta.operaciones[0]
            _, plano = ciclo.reducir(variable, op, a, b)
            seleccionar = np.argmin if op == "min" else np.argmax
            fila, columna = (int(i) for i in np.unravel_index(seleccionar(plano), g.forma))
        serie = ciclo.serie(variable)[a:b, fila, columna]
        resultados = []
        for op in consulta.operaciones:
            indices, mapa = ciclo.reducir(variable, op, a, b)
            indice = int(indices[fila, columna]) if indices is not None else 0
            valor = mapa[fila][columna]
            titulo = TITULOS[variable][("min", "max", "media", "hora").index(op)]
            resultados.append({"operacion": op, "titulo": titulo, "extremo": valor,
                               "hora": None if op == "media" else tiempos[indice]})
            if len(resultados) == 1:
                mapa_principal = mapa
        umbral = None
        if consulta.umbral:
            signo, limite = consulta.umbral
            comparar = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}[signo]
            horas = [t for t, cumple in zip(tiempos, comparar(serie, limite)) if cumple]
            umbral = {"signo": signo, "valor": limite, "horas": horas}
        return {
            "accion": "priorizar_helada" if consulta.priorizar else "consultar",
            "prioridades": self.priorizar_helada(ciclo, a, b) if consulta.priorizar else [],
            "altitud": round(float(g.dem[fila, columna])),
            "regional": consulta.regional, "umbral": umbral, **resultados[0], "resultados": resultados, "variable": variable,
            "contexto": contexto_de(consulta), "tema": tema_compatible(consulta),
            "unidad": UNIDADES[variable], "fila": fila, "columna": columna, "mapa": mapa_principal,
            "helada": bool(serie.min() < 0) if consulta.helada else None,
            "horas_disponibles": disponibles, "tiempos": tiempos, "serie": serie.astype(float).round(1).tolist(),
            "celda": [round(float(g.lats[fila]), 4), round(float(g.lons[columna]), 4)],
        }


def servir(host, puerto, motor, pesos=PESOS, *, modelo=None):
    if modelo is None:
        modelo = Modelo(ruta=pesos, motor=motor)
    pronostico = Pronostico(modelo)
    g = pronostico.modelo.grilla
    archivos = {"/": ("index.html", "text/html"), "/estilo.css": ("estilo.css", "text/css"),
                "/consulta.js": ("consulta.js", "text/javascript")}

    class Handler(BaseHTTPRequestHandler):
        def enviar(self, status, contenido, tipo="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", tipo + "; charset=utf-8")
            self.send_header("Content-Length", str(len(contenido)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(contenido)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def json(self, status, datos):
            self.enviar(status, json.dumps(datos, ensure_ascii=False, allow_nan=False).encode())

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path in archivos:
                nombre, tipo = archivos[url.path]
                self.enviar(200, (WEB / nombre).read_bytes(), tipo)
            elif url.path == "/api/grilla":
                self.json(200, {"lats": g.lats.tolist(), "lons": g.lons.tolist()})
            elif url.path == "/api/cambios":
                try:
                    version = parse_qs(url.query, max_num_fields=1)["version"][0]
                    cambio = pronostico.esperar_cambio(version)
                except (ValueError, KeyError):
                    self.json(400, {"error": "Falta la versión del pronóstico."})
                except RuntimeError as error:
                    self.json(503, {"error": str(error)})
                else:
                    self.enviar(200 if cambio else 204, b"", "text/plain")
            elif url.path == "/api/pronostico":
                try:
                    q = parse_qs(url.query, max_num_fields=4)
                    lat, lon, pregunta = float(q["lat"][0]), float(q["lon"][0]), q["q"][0]
                except (KeyError, ValueError):
                    self.json(400, {"error": "Completa las coordenadas y la pregunta."})
                    return
                try:
                    datos = pronostico.consultar(lat, lon, pregunta, q.get("contexto", [None])[0])
                except ValueError as error:
                    self.json(400, {"error": str(error)})
                except RuntimeError as error:
                    self.json(503, {"error": str(error)})
                else:
                    self.json(200, datos)
            else:
                self.json(404, {"error": "Ruta desconocida."})

    with ThreadingHTTPServer((host, puerto), Handler) as servidor:
        print(f"Cordillera · http://{host}:{puerto} · {motor}", flush=True)
        servidor.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sirve el visor Cordillera en la red local")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--puerto", type=int, default=8000)
    parser.add_argument("--motor", choices=("numpy", "mlx"), default="numpy")
    parser.add_argument("--pesos", type=Path, default=PESOS)
    parser.add_argument("--modelo", choices=("actual", "v17", "v18", "v23", "v25", "v26", "v26h", "v32"), default="actual")
    parser.add_argument("--pesos-v14", type=Path)
    parser.add_argument("--correccion-v17", type=Path)
    args = parser.parse_args()
    modelo = None
    try:
        if args.modelo != "v17" and (args.pesos_v14 is not None or args.correccion_v17 is not None):
            parser.error("--pesos-v14 y --correccion-v17 requieren --modelo v17.")
        if args.modelo != "actual":
            if args.motor != "numpy" or args.pesos != PESOS:
                parser.error(f"{args.modelo.upper()} requiere --motor numpy y sus checkpoints propios.")
            from app.modelo_v17 import CORRECCION_V17, ESTADOS_V18, PESOS_V14, ModeloV17

            try:
                if args.modelo == "v23":
                    modelo = ModeloV17.desde_v23()
                elif args.modelo == "v25":
                    modelo = ModeloV17.desde_v25()
                elif args.modelo in ("v26", "v26h", "v32"):
                    # Mismos pesos α que generaron el CSV enviado (verificacion_<modelo>.json).
                    # V32 = V26h + corrección de sesgo suavizada (train/sesgo_suave.py --base v26h).
                    from app.modelo_v17 import ROOT
                    import json
                    base = "v26h" if args.modelo == "v32" else args.modelo
                    verificacion = ROOT / "salidas" / f"candidato_{base}_mps" / f"verificacion_{base}.json"
                    alfas = json.loads(verificacion.read_text(encoding="utf-8"))["alfas"]
                    modelo = ModeloV17.desde_v26({k: alfas[k] for k in ("a4", "a5")})
                    if args.modelo == "v32":
                        with np.load(ROOT / "salidas" / "candidato_v32_mps" / "sesgo_v32.npz") as s:
                            modelo.sesgo = (s["lam"] * s["sesgo"]).reshape(70, 35, 4).astype(np.float32)
                else:
                    modelo = ModeloV17(
                        args.pesos_v14 or PESOS_V14, args.correccion_v17 or CORRECCION_V17,
                        estados_v18=ESTADOS_V18 if args.modelo == "v18" else None,
                    )
            except (OSError, ValueError, KeyError) as error:
                parser.error(str(error))
        servir(args.host, args.puerto, args.motor, args.pesos.resolve(), modelo=modelo)
    except KeyboardInterrupt:
        pass
