"""Intérprete local de preguntas sobre los campos horarios de Cordillera."""
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from math import sqrt
from pathlib import Path

LIMA = timezone(timedelta(hours=-5))
MODELO = Path(__file__).resolve().parents[1] / "models" / "consultas.json"
VARIABLES = ("temperatura", "viento", "humedad")
UNIDADES = {"temperatura": "°C", "viento": "km/h", "humedad": "%"}
OPERACIONES = {
    "min": r"min|leves?|liger[oa]s?|amain\w*|bajara mas|minim\w*|menor\w*|baj[oa]s?|debil\w*|suave\w*|flojo\w*|calm\w*|fri[oa]s?|sec[oa]s?|menos (?:viento|humedad|calor|intens[oa])",
    "max": r"max|maxim\w*|subira mas|mayor\w*|alt[oa]s?|picos?|fuert\w*|intens\w*|caluros\w*|mas (?:viento|humedad|calor|humed[oa])",
    "media": r"promedi\w*|medi[oa]s?",
}
SIN_CAMPO = "Puedo consultar temperatura, viento a 10 m, humedad relativa y heladas. Indica una variable."
SIN_PERIODO = "Indica hoy, mañana, una hora de Lima o las próximas N horas dentro del pronóstico."
INCOMPATIBLES = r"lluv\w*|llov\w*|lluev\w*|precipit\w*|rafag\w*|rachas?|presion|nieve|nevar\w*|nevara|suelo|radiacion|nubes?|nubos\w*|sensacion|probabilidad|direccion|evapora\w*|rocio|torment\w*|graniz\w*|marea\w*|visibilidad"
HORA = r"\ba\s+la[s]?\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b"
SIGUIENTES = r"\b(?:proximas|siguientes|en las siguientes)\s+(\d+)\s+horas?\b"


def normalizar(texto):
    return "".join(c for c in unicodedata.normalize("NFKD", texto.casefold())
                   if not unicodedata.combining(c))


def rasgos(palabra):
    cadena = "^" + palabra + "$"
    return {cadena[i:i + n] for n in (2, 3, 4) for i in range(len(cadena) - n + 1)}


@lru_cache(maxsize=1)
def pesos():
    return json.loads(MODELO.read_text(encoding="utf-8"))


@lru_cache(maxsize=2048)
def clase(palabra):
    modelo = pesos()
    rasgos_palabra = rasgos(palabra)
    suma = [0.0] * len(modelo["clases"])
    for rasgo in rasgos_palabra:
        fila = modelo["pesos"].get(rasgo)
        if fila:
            for i, peso in enumerate(fila):
                suma[i] += peso
    mejor = max(range(len(suma)), key=suma.__getitem__)
    if suma[mejor] / sqrt(len(rasgos_palabra)) >= 0.44:
        return modelo["clases"][mejor]
    return None


@dataclass(frozen=True)
class Periodo:
    dia: str = ""
    hora: int | None = None
    horas: int | None = None
    franja: tuple | None = None

    def describir(self):
        if self.horas:
            return f"próximas {self.horas} horas"
        partes = [self.dia]
        if self.hora is not None:
            partes.append(f"a las {self.hora}:00")
        elif self.franja:
            partes.append(f"entre {self.franja[0]}:00 y {self.franja[1]}:00")
        return " ".join(partes).strip()


@dataclass(frozen=True)
class Consulta:
    variable: str
    operaciones: tuple
    helada: bool
    periodo: Periodo
    umbral: tuple | None


FRANJAS = {"madrugada": (0, 5), "manana": (6, 11), "tarde": (12, 17), "noche": (18, 23)}
RANGO = r"\bentre\s+(?:las?\s+)?(\d{1,2})(?::00)?\s+y\s+(?:las?\s+)?(\d{1,2})(?::00)?\b"
LIMITE = (
    r"(?P<op>al menos|como minimo|como maximo|a lo sumo|por encima de|por debajo de|"
    r"superior(?:es)? a|inferior(?:es)? a|mayor(?:es)? (?:a|que)|menor(?:es)? (?:a|que)|mas de|menos de|"
    r"super(?:aran|ara|an|a|e)(?: los| las)?|baj(?:a|ara|e) de|>=|<=|>|<|≥|≤)"
    r"\s*(?P<valor>-?\d+(?:[.,]\d+)?|cero)\s*(?P<unidad>km/h|m/s|%|°\s*[cf]|grados(?: centigrados)?)?"
)
NOMBRES_OP = {"min": "mínimo", "max": "máximo", "media": "promedio", "hora": ""}


def leer_periodo(texto):
    if re.search(r"\b(?:ayer|pasado manana|lunes|martes|miercoles|jueves|viernes|sabado|domingo|semana|mes|anoche)\b|\d{1,4}[-/]\d", texto):
        raise ValueError(SIN_PERIODO)
    franjas = re.findall(r"\b(madrugada|tarde|noche)\b", texto)
    sin_manana = re.sub(r"\b(?:por la|de la|en la|esta) manana\b", "", texto)
    if sin_manana != texto or re.search(r"\btemprano\b", texto):
        franjas.append("manana")
    manana = bool(re.search(r"\bmanana\b", sin_manana))
    hoy = bool(re.search(r"\b(?:hoy|esta (?:noche|tarde|manana|madrugada))\b", texto))
    ahora = bool(re.search(r"\b(?:ahora|ahorita|actual|actualmente|este momento)\b", texto))
    dia = "ahora" if ahora else "mañana" if manana else "hoy" if hoy else ""
    rango = re.search(RANGO, texto)
    tramo = re.search(SIGUIENTES, texto)
    texto = re.sub(r"\b(?:al |a la |a )?mediodia\b", "a las 12:00", texto)
    texto = re.sub(r"\b(?:a la |a )?medianoche\b", "a las 0:00", texto)
    momento = re.search(HORA, texto)
    if (len(set(franjas)) > 1 or (hoy and manana) or (ahora and manana)
        or (ahora and any((franjas, rango, tramo, momento)))
        or (tramo and any((dia, franjas, rango, momento))) or (rango and (franjas or momento))):
        raise ValueError("Elige un solo periodo por consulta. " + SIN_PERIODO)
    franja = FRANJAS[franjas[0]] if franjas else None
    if rango:
        franja = (int(rango[1]), int(rango[2]))
        if not 0 <= franja[0] <= franja[1] < 24:
            raise ValueError("Usa dos horas del mismo día, entre 00:00 y 23:00.")
    hora = None
    if momento:
        hora = int(momento[1])
        minuto, ciclo = momento[2], momento[3]
        if minuto not in (None, "00") or hora > 23 or (ciclo and not 1 <= hora <= 12):
            raise ValueError("El pronóstico usa horas enteras de Lima. Por ejemplo, «a las 15:00».")
        if ciclo:
            hora = hora % 12 + 12 * (ciclo == "pm")
        elif franjas and 1 <= hora <= 12:
            hora = hora % 12 + 12 * (franjas[0] in ("tarde", "noche"))
        # «A las seis de la tarde» identifica las 18, incluso en el límite de la franja.
        franja = None
    n = int(tramo[1]) if tramo else None
    if n is not None and not 1 <= n <= 24:
        raise ValueError("Elige un horizonte de 1 a 24 horas.")
    resto = re.sub(RANGO, "", re.sub(SIGUIENTES, "", re.sub(HORA, "", texto)))
    return Periodo(dia, hora, n, franja), resto


def contexto_de(consulta):
    nombre = "helada" if consulta.helada else consulta.variable
    ops = " y ".join(NOMBRES_OP[op] for op in consulta.operaciones)
    return " ".join(parte for parte in (nombre, ops, consulta.periodo.describir()) if parte)


def leer_umbral(texto):
    coincidencias = list(re.finditer(LIMITE, texto))
    if not coincidencias:
        return None, texto
    if len(coincidencias) > 1:
        raise ValueError("Consulta un umbral por vez.")
    m = coincidencias[0]
    op = m["op"]
    if op in ("al menos", "como minimo", ">=", "≥"):
        signo = ">="
    elif op in ("como maximo", "a lo sumo", "<=", "≤"):
        signo = "<="
    else:
        signo = "<" if op.startswith(("menos", "menor", "inferior", "baj", "por debajo", "<")) else ">"
    valor = 0.0 if m["valor"] == "cero" else float(m["valor"].replace(",", "."))
    return (signo, valor, (m["unidad"] or "").replace(" ", "")), texto[:m.start()] + " " + texto[m.end():]


@lru_cache(maxsize=512)
def interpretar(pregunta, contexto=None):
    if len(pregunta) > 180:
        raise ValueError("Usa hasta 180 caracteres.")
    texto = normalizar(pregunta)
    texto = re.sub(r"\b([ap])\.?\s*m\b\.?", r"\1m", texto)
    if re.search(rf"\b(?:{INCOMPATIBLES})\b", texto):
        raise ValueError("Esa magnitud no está disponible. " + SIN_CAMPO)
    texto = re.sub(r"\b(superara|supera|bajara de) (?:el |la )?(viento|temperatura|humedad) (?:los |las )?", r"\2 \1 ", texto)
    umbral, limpio = leer_umbral(texto)
    periodo, resto = leer_periodo(limpio)
    resto = re.sub(r"\b(?:10\s*m(?:etros)?|2\s*m(?:etros)?)\b", "", resto)
    if re.search(r"\d|[<>≤≥]|\b(?:umbral|super\w*|exced\w*|debajo|encima|entre|desde|hasta las|nudos|millas|fahrenheit|kelvin|tendencia|dias|subiendo|bajando|diferencia|rapido|bloque|no|excepto)\b", resto):
        raise ValueError("Prueba una variable con mínimo, máximo, promedio, hora o un umbral. Por ejemplo, «¿el viento superará 20 km/h?»")
    etiquetas = {clase(p) for p in re.findall(r"[a-z]+", texto) if len(p) >= 3}
    helada = "helada" in etiquetas
    variables = set(VARIABLES).intersection(etiquetas)
    if helada:
        variables.add("temperatura")
    if len(variables) > 1:
        raise ValueError("Elige una variable por consulta para mostrar su mapa y su unidad.")
    # Un adjetivo implícito («frío») cede ante una operación explícita («promedio»).
    explicitas = {"min": r"min|minim[oa]s?", "max": r"max|maxim[oa]s?", "media": OPERACIONES["media"]}
    def detectar(patrones):
        return tuple(op for op, patron in patrones.items() if re.search(rf"\b(?:{patron})\b", limpio))
    if re.search(r"\bmenos (?:frio|humedo|seco|fuerte|debil|intens[oa])\b", limpio):
        limpio = re.sub(r"\bmenos (?:frio|seco|debil)\b", "maximo", limpio)
        limpio = re.sub(r"\bmenos (?:humedo|fuerte|intens[oa])\b", "minimo", limpio)
    operaciones = detectar(explicitas) or detectar(OPERACIONES)
    if variables:
        variable = variables.pop()
    else:
        palabras = set(re.findall(r"[a-z]+", resto))
        permitidas = set("y el la su los las cual sera es que de para hoy manana ahora por favor promedio media medio minimo minima maximo maxima menor mayor a en proximas tarde noche madrugada".split())
        if not contexto or palabras - permitidas or not (operaciones or periodo != Periodo()):
            raise ValueError(SIN_CAMPO)
        anterior = interpretar(contexto)
        variable = anterior.variable
        if periodo == Periodo():
            periodo = anterior.periodo
        if not operaciones and periodo.hora is None and periodo.dia != "ahora":
            operaciones = tuple(op for op in anterior.operaciones if op != "hora")
            helada = anterior.helada
    if umbral:
        signo, valor, unidad = umbral
        admitidas = {"temperatura": ("°c", "grados", "gradoscentigrados"), "viento": ("km/h", "m/s"), "humedad": ("%",)}
        if unidad and unidad not in admitidas[variable]:
            raise ValueError(f"Para {variable} usa {UNIDADES[variable]}.")
        if not operaciones:
            operaciones = ("min",) if signo.startswith("<") else ("max",)
        umbral = signo, valor * (3.6 if unidad == "m/s" else 1)
    if helada and (umbral or (operaciones and operaciones != ("min",))):
        raise ValueError("La señal de helada usa temperatura inferior a 0 °C. Para otro umbral pregunta por temperatura.")
    if not operaciones:
        if helada:
            operaciones = ("min",)
        elif periodo.hora is not None or periodo.dia == "ahora":
            operaciones = ("hora",)
        elif variable == "temperatura" and not re.search(r"calor|calient", texto):
            operaciones = ("min",)
        else:
            operaciones = ("max",)
    return Consulta(variable, operaciones, helada, periodo, umbral)


def intervalo(consulta, tiempos, ahora):
    """Índices contiguos de horas vigentes. Las horas de los dos límites se incluyen."""
    p = consulta.periodo
    actual = datetime.fromtimestamp(ahora, LIMA).replace(minute=0, second=0, microsecond=0)
    fin = actual + timedelta(hours=p.horas or 24)
    inicio = actual
    if p.dia in ("hoy", "mañana"):
        inicio = actual.replace(hour=0) + timedelta(days=int(p.dia == "mañana"))
        fin = inicio + timedelta(days=1)
    if p.dia == "ahora":
        fin = actual + timedelta(hours=1)
    def utc(fecha):
        return fecha.astimezone(timezone.utc).strftime("%Y%m%d%H")
    a, b = (int(tiempos.searchsorted(utc(t))) for t in (max(actual, inicio), fin))
    if p.hora is not None or p.franja:
        horas = (p.hora, p.hora) if p.hora is not None else p.franja
        for i in range(a, b):
            h = (int(tiempos[i][-2:]) - 5) % 24
            if horas[0] <= h <= horas[1]:
                a = i
                # Una franja sin fecha se refiere a su primera aparición.
                comienzo = datetime.strptime(str(tiempos[i]), "%Y%m%d%H").replace(tzinfo=timezone.utc)
                limite = comienzo + timedelta(hours=horas[1] - h + 1)
                b = min(b, int(tiempos.searchsorted(utc(limite))))
                break
        else:
            a = b
    if a >= b:
        raise ValueError("El pronóstico vigente no cubre esa hora de Lima. Consulta la tabla de horas disponibles.")
    return a, b
