import argparse
import hashlib
import json
import re
import tempfile
import time
import unicodedata
from datetime import datetime, timezone
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from urllib.parse import parse_qs, urlsplit

import numpy as np
import requests

from app.gfs_forecast import get_gfs_forecast
from app.modelo import Modelo, PESOS, ROOT, ventanas

WEB = ROOT / "app" / "web"
CACHE = ROOT / "data" / "pronostico_cache.npz"
TTL = 3600
TEMAS = {
    "helada": (r"helad\w*|congel\w*|escarcha", "Temperatura mínima", "°C"),
    "viento": (r"vientos?|sopla\w*", "Viento máximo a 10 m", "km/h"),
    "humedad": (r"humedad|humed[oa]s?", "Humedad máxima a 2 m", "%"),
    "calor": (r"calor|temperatura maxima|maxima temperatura", "Temperatura máxima", "°C"),
    "temperatura": (r"temperatura\w*|fri[oa]s?|grados", "Temperatura mínima", "°C"),
}


def tema_de(pregunta):
    if len(pregunta) > 180:
        raise ValueError("Usa hasta 180 caracteres.")
    normal = unicodedata.normalize("NFKD", pregunta.casefold())
    limpio = "".join(c for c in normal if not unicodedata.combining(c))
    if re.search(r"\brafagas?\b", limpio):
        raise ValueError("Prueba «viento máximo» para consultar la velocidad estimada a 10 m.")
    for tema, (patron, _, _) in TEMAS.items():
        if re.search(rf"\b(?:{patron})\b", limpio):
            return tema
    raise ValueError("Pregunta por helada, temperatura, humedad o viento.")


class Pronostico:
    def __init__(self, modelo, ruta=CACHE):
        self.modelo, self.ruta = modelo, ruta
        self.id_modelo = hashlib.sha256(PESOS.read_bytes()).hexdigest()
        self.bloqueo = Lock()
        self.proximo_intento = self.actualizado = 0
        self.tiempos = np.empty(0, dtype="U10")
        self.valores = np.empty((0, *modelo.grilla.forma, 4), dtype=np.float32)
        try:
            with np.load(ruta, allow_pickle=False) as archivo:
                valores, tiempos = archivo["y"], archivo["t"]
                if (archivo["modelo"].item() == self.id_modelo
                    and valores.shape == (len(tiempos), *modelo.grilla.forma, 4)
                    and np.isfinite(valores).all() and np.all(tiempos[:-1] < tiempos[1:])):
                    self.valores, self.tiempos = valores, tiempos
                    self.actualizado = archivo["actualizado"].item()
        except (OSError, KeyError, ValueError):
            pass

    def guardar(self):
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.ruta.parent, suffix=".npz", delete=False) as f:
            temporal = self.ruta.parent / f.name
        try:
            np.savez_compressed(temporal, y=self.valores, t=self.tiempos,
                                modelo=self.id_modelo, actualizado=self.actualizado)
            temporal.replace(self.ruta)
        finally:
            temporal.unlink(missing_ok=True)

    def actualizar(self, ahora):
        hora = datetime.fromtimestamp(ahora, timezone.utc).strftime("%Y%m%d%H")
        corte = int(self.tiempos.searchsorted(hora))
        disponible = corte < len(self.tiempos)
        if disponible and ahora - self.actualizado < TTL:
            return corte, "caché"
        if ahora >= self.proximo_intento:
            try:
                x, tiempos = get_gfs_forecast(forecast_hours=24)
                futuro = tiempos >= hora
                if not futuro.any():
                    raise RuntimeError("El GFS recibido no cubre horas futuras.")
                y = self.modelo.predecir(ventanas(x, tiempos)[futuro], tiempos[futuro])
                if not np.isfinite(y).all():
                    raise RuntimeError("El cálculo devolvió valores incompletos.")
            except (requests.RequestException, OSError, KeyError, ValueError, RuntimeError) as error:
                print(f"No se actualizó el GFS: {error}", flush=True)
                self.proximo_intento = ahora + 120
            else:
                self.valores, self.tiempos = y, tiempos[futuro]
                self.actualizado = time.time()
                self.reducir.cache_clear()
                try:
                    self.guardar()
                except OSError as error:
                    print(f"No se guardó el caché en disco: {error}", flush=True)
                return 0, "actualizado"
        if disponible:
            return corte, "caché sin actualizar"
        raise RuntimeError("Open-Meteo aún no entregó un pronóstico. Vuelve a intentar en dos minutos.")

    @lru_cache(maxsize=96)
    def reducir(self, corte, tema):
        valores = self.valores[corte:]
        if tema == "viento":
            serie = np.hypot(valores[..., 2], valores[..., 3]) * 3.6
        elif tema == "humedad":
            serie = valores[..., 0]
        else:
            serie = valores[..., 1] - 273.15
        indices = (serie.argmax(0) if tema in ("viento", "humedad", "calor") else serie.argmin(0))
        mapa = np.take_along_axis(serie, indices[None], axis=0)[0]
        return serie, indices, mapa.astype(float).round(1).tolist()

    def consultar(self, lat, lon, pregunta):
        g = self.modelo.grilla
        redondeo = 0.00005
        if not (float(g.lats[0]) - redondeo <= lat <= float(g.lats[-1]) + redondeo
                and float(g.lons[0]) - redondeo <= lon <= float(g.lons[-1]) + redondeo):
            raise ValueError("Elige un punto dentro de la cobertura del mapa.")
        fila = int(np.argmin(np.abs(g.lats - lat)))
        columna = int(np.argmin(np.abs(g.lons - lon)))
        tema = tema_de(pregunta)
        _, titulo, unidad = TEMAS[tema]
        with self.bloqueo:
            corte, origen = self.actualizar(time.time())
            serie, indices, mapa = self.reducir(corte, tema)
            indice = int(indices[fila, columna])
            valores = serie[:, fila, columna]
            return {
                "tema": tema, "titulo": titulo, "unidad": unidad,
                "fila": fila, "columna": columna, "mapa": mapa,
                "extremo": round(float(valores[indice]), 1),
                "hora": str(self.tiempos[corte + indice]),
                "helada": bool(valores[indice] < 0) if tema == "helada" else None,
                "tiempos": self.tiempos[corte:].tolist(),
                "serie": valores.astype(float).round(1).tolist(),
                "celda": [round(float(g.lats[fila]), 4), round(float(g.lons[columna]), 4)],
                "actualizado": self.actualizado,
                "origen": origen,
            }


def servir(host, puerto, motor):
    pronostico = Pronostico(Modelo(motor=motor))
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
            self.wfile.write(contenido)

        def json(self, status, datos):
            self.enviar(status, json.dumps(datos, ensure_ascii=False, allow_nan=False).encode())

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path in archivos:
                nombre, tipo = archivos[url.path]
                self.enviar(200, (WEB / nombre).read_bytes(), tipo)
            elif url.path == "/api/grilla":
                self.json(200, {"lats": g.lats.tolist(), "lons": g.lons.tolist()})
            elif url.path == "/api/pronostico":
                try:
                    q = parse_qs(url.query, max_num_fields=3)
                    lat, lon, pregunta = float(q["lat"][0]), float(q["lon"][0]), q["q"][0]
                except (KeyError, ValueError):
                    self.json(400, {"error": "Completa las coordenadas y la pregunta."})
                    return
                try:
                    datos = pronostico.consultar(lat, lon, pregunta)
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
    args = parser.parse_args()
    try:
        servir(args.host, args.puerto, args.motor)
    except KeyboardInterrupt:
        pass
