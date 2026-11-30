"""Intérprete local de preguntas sobre los campos horarios de Cordillera."""
import json
import re
import unicodedata
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from math import sqrt
from pathlib import Path

LIMA = timezone(timedelta(hours=-5))
HORAS_GFS = 48
DIAS = {"hoy": 0, "mañana": 1, "pasado mañana": 2}
MODELO = Path(__file__).resolve().parents[1] / "models" / "consultas.json"
VARIABLES = ("temperatura", "viento", "humedad")
UNIDADES = {"temperatura": "°C", "viento": "km/h", "humedad": "%"}
OPERACIONES = {
    "min": r"min|leves?|liger[oa]s?|amain\w*|bajara mas|minim\w*|menor\w*|baj[oa]s?|debil\w*|suave\w*|flojo\w*|calm\w*|fri[oa]s?|sec[oa]s?|menos (?:viento|humedad|calor|intens[oa])",
    "max": r"max|maxim\w*|subira mas|mayor\w*|alt[oa]s?|picos?|fuert\w*|intens\w*|caluros\w*|mas (?:viento|humedad|calor|humed[oa])",
    "media": r"promedi\w*|medi[oa]s?",
}
SIN_CAMPO = "Indica temperatura, viento a 10 m, humedad relativa o heladas. Por ejemplo, «¿a qué hora soplará menos?»"
SIN_PERIODO = "Indica hoy, mañana, una hora de Lima o las próximas N horas dentro del pronóstico."
INCOMPATIBLES = r"lluv\w*|llov\w*|lluev\w*|precipit\w*|rafag\w*|rachas?|presion|nieve|nevar\w*|nevara|suelo|radiacion|nubes?|nubos\w*|sensacion|probabilidad|direccion|evapora\w*|rocio|torment\w*|graniz\w*|marea\w*|visibilidad"
HORA = r"\ba\s+la[s]?\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b"
SIGUIENTES = r"\b(?:proximas|siguientes)\s+(\d+)\s+horas?\b"
HORAS_LETRAS = dict(zip("una dos tres cuatro cinco seis siete ocho nueve diez once doce".split(), range(1, 13)))
OPERACION_EXPLICITA = {
    "min": r"min|minim[oa]s?|menor(?:es)?|mas baj[oa]s?|punto mas frio|mas (?:debil|suave)|menos (?:viento|intens[oa]|humedad|fuerza)",
    "max": r"max|maxim[oa]s?|mayor(?:es)?|mas alt[oa]s?|pico(?:s)?|tope|punto mas caluroso|mas (?:fuerte|intens[oa]|calor)",
    "media": r"promedi\w*|medi[oa]s?|media aritmetica|valor tipico|en un dia tipico|en promedio",
}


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
        if self.dia == "dentro":
            return f"dentro de {self.hora} horas"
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
    regional: bool = False
    priorizar: bool = False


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
    if re.search(r"\b(?:ayer|lunes|martes|miercoles|jueves|viernes|sabado|domingo|semana|mes|anoche)\b|\d{1,4}[-/]\d", texto):
        raise ValueError(SIN_PERIODO)
    franjas = re.findall(r"\b(madrugada|tarde|noche)\b", texto)
    sin_manana = re.sub(r"\b(?:por la|de la|en la|esta) manana\b", "", texto)
    if sin_manana != texto or re.search(r"\btemprano\b", texto):
        franjas.append("manana")
    manana = bool(re.search(r"\bmanana\b", sin_manana))
    hoy = bool(re.search(r"\b(?:hoy|esta (?:noche|tarde|manana|madrugada))\b", texto))
    ahora = bool(re.search(r"\b(?:ahora|ahorita|actual|actualmente|este momento)\b", texto))
    if ahora:
        dia = "ahora"
    elif re.search(r"\bpasado manana\b", sin_manana):
        dia = "pasado mañana"
    else:
        dia = "mañana" if manana else "hoy" if hoy else ""
    rango = re.search(RANGO, texto)
    tramo = re.search(SIGUIENTES, texto)
    texto = re.sub(r"\b(?:al |a la |a )?mediodia\b", "a las 12:00", texto)
    texto = re.sub(r"\b(?:a la |a )?medianoche\b", "a las 0:00", texto)
    momento = re.search(HORA, texto)
    dentro = re.search(r"\bdentro de (\d+) horas?\b", texto)
    if (len(set(franjas)) > 1 or (hoy and manana) or (ahora and manana)
        or (ahora and any((franjas, rango, tramo, momento, dentro)))
        or (dentro and any((dia, franjas, tramo, rango, momento)))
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
    if n is not None and not 1 <= n <= HORAS_GFS:
        raise ValueError(f"Elige un horizonte de 1 a {HORAS_GFS} horas.")
    if dentro:
        n = int(dentro[1])
        if not 0 <= n < HORAS_GFS:
            raise ValueError(f"Elige una hora dentro de las próximas {HORAS_GFS} horas.")
        hora = n
        dia = "dentro"
    resto = re.sub(r"\bdentro de \d+ horas?\b", "", texto)
    resto = re.sub(RANGO, "", re.sub(SIGUIENTES, "", re.sub(HORA, "", resto)))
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
    texto = re.sub(r"\b(?:me puedes decir|me podrias decir|quisiera saber|por favor|porfa|dime|muestrame|indicame)\b", "", texto)
    numeros = "|".join(HORAS_LETRAS)
    texto = re.sub(rf"(\b(?:a las? |proximas |siguientes |entre las |y las )|\bdentro de )({numeros})\b",
                   lambda m: f"{m[1]}{HORAS_LETRAS[m[2]]}", texto)
    texto = re.sub(r"\b(?:de aqui a|en las proximas) (\d+) horas?\b", r"proximas \1 horas", texto)
    texto = re.sub(r"\b(?:promeido|proemdio|promdeio)\b", "promedio", texto)
    texto = re.sub(r"\b(?:pega|sopla|soplara) menos(?: el viento)?\b", "viento minimo", texto)
    texto = re.sub(r"\b(?:resto de (?:la jornada|el dia)|resto del dia)\b", "hoy", texto)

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
    # Una operación explícita («promedio») tiene prioridad sobre adjetivos implícitos.
    def detectar(patrones):
        return tuple(op for op, patron in patrones.items() if re.search(rf"\b(?:{patron})\b", limpio))
    if re.search(r"\bmenos (?:frio|humedo|seco|fuerte|debil|intens[oa])\b", limpio):
        limpio = re.sub(r"\bmenos (?:frio|seco|debil)\b", "maximo", limpio)
        limpio = re.sub(r"\bmenos (?:humedo|fuerte|intens[oa])\b", "minimo", limpio)
    operaciones = detectar(OPERACION_EXPLICITA)
    if not operaciones:
        palabras_operacion = {clase(p) for p in re.findall(r"[a-z]+", resto) if len(p) >= 4}
        operaciones = tuple(op for op in OPERACIONES if op in palabras_operacion)
        if len(operaciones) > 1:
            operaciones = ()
    operaciones = operaciones or detectar(OPERACIONES)
    if variables == {"viento"} and not operaciones and re.search(r"\b(?:se calme|afloj|amain|sopl\w* menos)", limpio):
        operaciones = ("min",)
    if variables:
        variable = variables.pop()
    else:
        palabras = set(re.findall(r"[a-z]+", resto))
        permitidas = set("y el la su los las cual sera es que de para hoy manana ahora mas a en proximas tarde noche madrugada punto valor".split())
        for op in operaciones:
            permitidas.update(re.findall(r"[a-z]+", " ".join(
                m.group(0) for m in re.finditer(rf"\b(?:{OPERACION_EXPLICITA[op]})\b", resto)
            )))
        permitidas.update(p for p in palabras if clase(p) in operaciones)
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
    regional = bool(re.search(r"\b(?:donde|en que (?:zona|celda|parte|lugar|sector))\b", re.sub(r"\bhasta donde\b", "", texto)))
    if regional and (len(operaciones) != 1 or operaciones[0] not in ("min", "max")):
        raise ValueError("Para localizar una celda en toda la grilla, indica si buscas el mínimo o el máximo.")
    return Consulta(variable, operaciones, helada, periodo, umbral, regional)


def planificar(pregunta, contexto=None):
    texto = normalizar(pregunta)
    accion = re.search(r"\b(?:prioriza\w*|revis(?:ar|o) primero|proteg(?:er|o) primero|atend(?:er|o) primero|inspeccion(?:ar|o) primero)\b", texto)
    if accion:
        consulta = interpretar(pregunta, contexto)
        if not consulta.helada or consulta.umbral or consulta.regional:
            raise ValueError("Para priorizar por helada, indica un periodo. Ejemplo: «¿Qué parcelas reviso primero por helada mañana?»")
        return (replace(consulta, priorizar=True),)
    # Cada parte compuesta debe nombrar su variable y lo que quiere calcular.
    try:
        return (interpretar(pregunta, contexto),)
    except ValueError as error:
        partes = re.split(r"[,;]|\s+y\s+", pregunta, flags=re.IGNORECASE)
        if (not 2 <= len(partes) <= 3 or len(pregunta) > 180 or not all(
            re.search(r"\b(?:minim\w*|maxim\w*|mas (?:alt[oa]|baj[oa])|medi[oa]s?|promedi\w*|a la[s]?|ahora)\b",
                      normalizar(p)) for p in partes
        )):
            raise error
        consultas = tuple(interpretar(p.strip()) for p in partes)
        if len({c.variable for c in consultas}) != len(consultas) or any(c.regional for c in consultas):
            raise error
        periodos = {c.periodo for c in consultas if c.periodo != Periodo()}
        if len(periodos) == 1:
            periodo = periodos.pop()
            consultas = tuple(replace(c, periodo=periodo) if c.periodo == Periodo() else c for c in consultas)
        return consultas


def intervalo(consulta, tiempos, ahora):
    """Índices contiguos de horas vigentes. Las horas de los dos límites se incluyen."""
    p = consulta.periodo
    actual = datetime.fromtimestamp(ahora, LIMA).replace(minute=0, second=0, microsecond=0)
    fin = actual + timedelta(hours=p.horas or 24)
    inicio = actual
    if p.dia in DIAS:
        inicio = actual.replace(hour=0) + timedelta(days=DIAS[p.dia])
        fin = inicio + timedelta(days=1)
    hora = p.hora
    if p.dia == "ahora":
        fin = actual + timedelta(hours=1)
    elif p.dia == "dentro":
        inicio = actual + timedelta(hours=p.hora)
        fin = inicio + timedelta(hours=1)
        hora = None
    def utc(fecha):
        return fecha.astimezone(timezone.utc).strftime("%Y%m%d%H")
    a, b = (int(tiempos.searchsorted(utc(t))) for t in (max(actual, inicio), fin))
    if hora is not None or p.franja:
        horas = (hora, hora) if hora is not None else p.franja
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
