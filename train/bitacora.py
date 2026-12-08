"""Registra comparaciones históricas y diagnostica errores causales de V14."""

import argparse
import fcntl
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
SALIDA = ROOT / "salidas/bitacora"
FUENTES = (
    "experimentos_v14_mps/resultados_v14_ensamble_12.json",
    "experimentos_v15_mps/resultados_v15.json",
    "experimentos_v17_mps/resultados_v17.json",
    "experimentos_v17_rff_mps/resultados_v17.json",  # V17 enviado (12/12); el anterior es la mezcla descartada
    "experimentos_v18_mps/resultados_v18.json",
    "experimentos_v19/resultados_v19.json",
    "experimentos_v20/resultados_v20.json",
    "experimentos_v21/resultados_v21.json",
)
CANALES = ("RH", "T", "U", "V")
UNIDADES = dict(zip(CANALES, ("pp", "K", "m/s", "m/s")))
EXTREMOS = ("RH_seca", "RH_saturada", "U_viento_intenso", "V_viento_intenso",
            "rapidez_viento_intenso")
EPSILON = 0.0003
LIMITE_RMSE = 0.005


def _finito(valor):
    return isinstance(valor, (int, float)) and not isinstance(valor, bool) and math.isfinite(valor)


def gate(filas, epsilon=EPSILON, guardrails=None):
    """Evalúa un candidato contra una base en sus tramos de desarrollo.

    Los límites son fracciones relativas de RMSE, por canal o por extremo.
    Las filas deben aportar métricas pareadas y pertenecer al mismo experimento.
    """
    if not _finito(epsilon) or epsilon < 0:
        raise ValueError("epsilon debe ser finito y no negativo")
    limites = {
        "rmse": dict.fromkeys(CANALES, LIMITE_RMSE),
        "extremos": dict.fromkeys(EXTREMOS, LIMITE_RMSE),
    }
    for grupo, valores in (guardrails or {}).items():
        if grupo not in limites or valores.keys() - limites[grupo].keys():
            raise ValueError(f"Guardrail desconocido en {grupo}")
        if any(not _finito(valor) or valor < 0 for valor in valores.values()):
            raise ValueError(f"Límite inválido en {grupo}")
        limites[grupo].update(valores)

    rechazos, empates, faltantes = [], [], []
    vistas, comparaciones = set(), set()
    for fila in filas:
        llave = (fila.get("corte"), bool(fila.get("adicional")), fila["tramo"])
        tramo = " ".join(str(parte) for parte in llave if parte)
        if llave in vistas:
            rechazos.append(f"{tramo} · tramo duplicado")
        vistas.add(llave)
        comparaciones.add((fila.get("sha256"), fila.get("candidato"), fila.get("base")))
        problema = fila.get("problema")
        delta = fila.get("delta")
        if problema or not _finito(delta):
            rechazos.append(f"{tramo} · {problema or 'delta ausente o inválido'}")
        elif delta < -epsilon:
            rechazos.append(f"{tramo} · pérdida de skill {delta:+.8f}")
        elif delta <= epsilon:
            empates.append(f"{tramo} · delta {delta:+.8f} dentro de ±{epsilon:g}")

        for grupo, medidas in limites.items():
            candidatos = fila.get(grupo)
            bases = fila.get(f"{grupo}_base")
            for medida, limite in medidas.items():
                candidato, base = (candidatos or {}).get(medida), (bases or {}).get(medida)
                if grupo == "extremos":
                    if (candidatos is not None and bases is not None
                            and medida not in candidatos and medida not in bases):
                        # Los informes omiten regímenes sin observaciones.
                        continue
                    candidato, base = candidato or {}, base or {}
                    if "n" in candidato and "n" in base:
                        if candidato["n"] != base["n"]:
                            rechazos.append(f"{tramo} · muestras incompatibles en {medida}")
                        elif candidato["n"] == 0:
                            continue
                    candidato, base = candidato.get("rmse"), base.get("rmse")
                if not all(_finito(x) and x >= 0 for x in (candidato, base)):
                    faltantes.append(f"{tramo} · RMSE pareado ausente o inválido en {medida}")
                elif candidato > base * (1 + limite):
                    variacion = f"{candidato / base - 1:+.2%}" if base else f"0 → {candidato:g}"
                    rechazos.append(f"{tramo} · {medida} {variacion} supera {limite:.2%}")

    if not vistas:
        rechazos.append("Sin tramos de desarrollo evaluables")
    if len(comparaciones) > 1:
        rechazos.append("Se mezclaron corridas, candidatos o bases distintos")
    if rechazos:
        veredicto, razones = "rechazo", rechazos
    elif empates:
        veredicto, razones = "empate", empates
    elif faltantes:
        veredicto, razones = "rechazo", ["Guardrails incompletos"]
    else:
        veredicto, razones = "pasa_desarrollo", ["Todos los tramos superan epsilon y sus guardrails"]
    return dict(veredicto=veredicto, razones=razones, guardrails_sin_datos=faltantes,
                tramos=len(vistas), epsilon=epsilon, guardrails=limites)


def _metricas_planas(fila, modelo):
    return {"skill": fila[modelo], **{clave: fila.get(f"{clave}_{modelo}")
            for clave in ("rmse", "sesgo", "extremos")}}


def _comparaciones(version, datos):
    """Adapta los formatos existentes a candidato, base, tramo y métricas pareadas."""
    if version == "v14":
        for variante, filas in datos["detalle"].items():
            for fila in filas:
                for base in ("v11", "v13"):
                    yield (variante, base, fila, _metricas_planas(fila, "v14"),
                           _metricas_planas(fila, base))
        return
    if version == "v20":
        for corte, bloque in datos["resultados"].items():
            for tramo, metricas in bloque["metricas"].items():
                nombre = {"horario_csv": "horario CSV", "todas_las_horas": "todas las horas"}[tramo]
                fila = dict(corte=corte, tramo=nombre, periodo=bloque["clase"],
                            adicional=corte == "2024062300")
                yield version, "v14", fila, metricas, metricas["v14"]
        return

    for fila in datos["detalle"]:
        if version in ("v15", "v17"):
            nombre = "v17_mezcla" if version == "v17" and "aporte_v16" in datos else version
            yield nombre, "v14", fila, _metricas_planas(fila, version), _metricas_planas(fila, "v14")
        elif version == "v18":
            yield version, "v14", fila, fila.get("bagging"), fila["v14"]
        elif version == "v19":
            for base in ("v14", "v17"):
                for alpha, metricas in fila["candidatos"].items():
                    periodo = fila["periodo"]
                    if alpha != str(datos["seleccion"]):
                        periodo = "diseno"
                    yield f"v19/alpha={alpha}", base, dict(fila, periodo=periodo), metricas, fila[base]
        elif version == "v21":
            for variante, entrada in fila["variantes"].items():
                yield f"v21/{variante}", "v17", fila, entrada["metricas"], fila["v17"]


def _version(ruta):
    return ruta.stem.split("_")[1]


def _filas(ruta, contenido, digest):
    version = _version(ruta)
    resumen = contenido.get("resumen", {})
    git = contenido.get("git_revision") or contenido.get("git")
    dispositivo = contenido.get("dispositivo")
    if version == "v18" and resumen.get("tramos_medidos", 0) > 0:
        dispositivo = contenido.get("dispositivo_solicitado")
    if not dispositivo and ruta.parent.name.endswith("_mps") and version != "v18":
        dispositivo = "mps (carpeta del informe)"
    for candidato, base, tramo, medidas, referencia in _comparaciones(version, contenido):
        medidas = medidas or {}
        skill, skill_base = medidas.get("skill"), referencia.get("skill")
        delta = skill - skill_base if _finito(skill) and _finito(skill_base) else None
        original = resumen.get(candidato, resumen.get(candidato.removeprefix("v21/"), resumen))
        yield dict(
            run_id=contenido.get("run_id") or digest,
            fuente=str(ruta.relative_to(ROOT) if ruta.is_relative_to(ROOT) else ruta),
            sha256=digest, git_revision=git, dispositivo=dispositivo,
            dispositivo_solicitado=contenido.get("dispositivo_solicitado"),
            candidato=candidato, base=base, base_sha256=contenido.get(f"base_{base}_sha256"),
            corte=tramo["corte"], adicional=tramo.get("adicional", tramo["corte"] == "2024062300"),
            tramo=tramo["tramo"],
            periodo=tramo.get("periodo", "desarrollo reutilizado"),
            skill=skill, skill_base=skill_base, delta=delta,
            **{clave: medidas.get(clave) for clave in ("rmse", "sesgo", "extremos")},
            **{f"{clave}_base": referencia.get(clave) for clave in ("rmse", "sesgo", "extremos")},
            problema=("El informe declara una comparación no causal"
                      if contenido.get("causal") is False else None if medidas else
                      resumen.get("error") or "Candidato sin medición"),
            gate_original=contenido.get("gate", {}).get("pasa", original.get("aceptado")),
        )


def _decisiones(filas, epsilon=EPSILON, guardrails=None):
    grupos = defaultdict(list)
    for fila in filas:
        grupos[(fila["sha256"], fila["candidato"], fila["base"])].append(fila)
    decisiones = {}
    for clave, comparaciones in grupos.items():
        evaluadas = [fila for fila in comparaciones if fila["periodo"] != "diseno"]
        decisiones[clave] = gate(evaluadas, epsilon, guardrails)
    return decisiones


def _leer_registro(registro):
    if not registro.exists():
        return []
    with registro.open(encoding="utf-8") as archivo:
        return [json.loads(linea) for linea in archivo]


def _escribir(ruta, contenido):
    # El reemplazo conserva el prefijo del JSONL y evita publicar una fila cortada.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=ruta.parent, delete=False) as archivo:
        temporal = Path(archivo.name)
        try:
            archivo.write(contenido)
            archivo.close()
            temporal.replace(ruta)
        finally:
            temporal.unlink(missing_ok=True)


def registrar(fuentes=None, salida=SALIDA):
    """Añade cada informe por hash de contenido y devuelve las filas incorporadas."""
    if fuentes is None:
        fuentes = [ROOT / "salidas" / nombre for nombre in FUENTES
                   if (ROOT / "salidas" / nombre).is_file()]
    salida.mkdir(parents=True, exist_ok=True)
    registro = salida / "registro.jsonl"
    with (salida / "registro.lock").open("a") as bloqueo:
        fcntl.flock(bloqueo.fileno(), fcntl.LOCK_EX)
        conocidos = {fila["sha256"] for fila in _leer_registro(registro)}
        nuevas = []
        for ruta in fuentes:
            contenido = ruta.read_bytes()
            digest = hashlib.sha256(contenido).hexdigest()
            if digest in conocidos:
                continue
            filas = list(_filas(ruta, json.loads(contenido), digest))
            if not filas:
                raise ValueError(f"{ruta} no contiene tramos reconocidos")
            decisiones = _decisiones(filas)
            for fila in filas:
                clave = (digest, fila["candidato"], fila["base"])
                fila["gate"] = decisiones[clave]["veredicto"]
            conocidas = {(f["candidato"], f["base"], f["corte"], f["adicional"], f["tramo"]) for f in filas}
            if len(conocidas) != len(filas):
                raise ValueError(f"Comparaciones duplicadas en {ruta}")
            nuevas.extend(filas)
            conocidos.add(digest)
        if nuevas:
            prefijo = registro.read_text(encoding="utf-8") if registro.exists() else ""
            lineas = "".join(json.dumps(fila, ensure_ascii=False, allow_nan=False) + "\n" for fila in nuevas)
            _escribir(registro, prefijo + lineas)
    return nuevas


def diagnosticar(datos=ROOT / "data", salida=SALIDA):
    """Reconstruye los cinco bloques V14 en CPU y mide WRF menos V14."""
    import numpy as np

    from train.experimento_v14 import CORTE_ADICIONAL, FIN_OFICIAL, VENTANAS
    from train.experimento_v19_residuo import (
        BASE_SHA, cargar_bloques_hasta_v13, metricas, prediccion_v14, sha256, tramos,
    )

    raiz = ROOT / "salidas"
    c12, c13, c14 = (raiz / f"experimentos_v{n}_mps/cache" for n in (12, 13, 14))
    # El cargador reconstruye y escribe V10 cuando falta un caché.
    for ruta in [*(c12 / f"mapas-{corte}.npz" for corte in VENTANAS),
                 c12 / f"mapas-{CORTE_ADICIONAL}-{FIN_OFICIAL}.npz"]:
        if not ruta.is_file():
            raise FileNotFoundError(ruta)
    checkpoint = raiz / "candidato_v14_mps/cordillera_v14.npz"
    if sha256(checkpoint) != BASE_SHA:
        raise ValueError("El checkpoint V14 no coincide con la referencia causal")

    referencia = raiz / FUENTES[0]
    filas = json.loads(referencia.read_text())["detalle"]["U2+U3+U4+U5+M1_ch"]
    skills = {(f["corte"], f["adicional"], f["tramo"]): f["v14"] for f in filas}
    grilla, _, tiempos, _, _, _, bloques = cargar_bloques_hasta_v13(datos, c12, c13, True)
    bloques = sorted((b for b in bloques if b["evaluar"]), key=lambda b: b["corte"])
    if [b["corte"] for b in bloques] != [*VENTANAS[2:], CORTE_ADICIONAL]:
        raise ValueError("La reconstrucción no produjo las cinco ventanas esperadas")

    dem = grilla.dem.ravel()
    cuartiles = np.quantile(dem, [0.25, 0.5, 0.75])
    bandas = np.searchsorted(cuartiles, dem, side="right")

    max_error = 0
    estadisticas = defaultdict(dict)
    medias_celda, rangos = [], {}
    suma_cuadrados = np.zeros(len(CANALES))
    for i, bloque in enumerate(bloques):
        pred, deltas = prediccion_v14(bloque, c14)
        del deltas
        wrf = bloque["y"]
        corte = bloque["corte"]
        residual = wrf - pred
        if not np.isfinite(residual).all():
            raise ValueError(f"Residuo no finito en {corte}")
        for nombre, mascara in tramos(bloque):
            skill, _ = metricas(pred[mascara], wrf[mascara], bloque["clima"][mascara])
            max_error = max(max_error, abs(skill - skills[(corte, bloque["adicional"], nombre)]))
        if max_error > 1e-5:
            raise ValueError(f"V14 no reproduce el skill de referencia en {corte}, error {max_error:.9g}")

        fechas = tiempos[bloque["idx"]]
        conservar = fechas < bloques[i + 1]["corte"] if i + 1 < len(bloques) else np.ones(len(fechas), bool)
        fechas = fechas[conservar]
        if not fechas.size:
            raise ValueError(f"No hay horas sin solapamiento en {corte}")
        residual, wrf, horas_utc = residual[conservar], wrf[conservar], bloque["horas"][conservar]
        rangos[corte] = dict(desde=str(fechas[0]), hasta=str(fechas[-1]), horas=len(fechas),
                             horas_excluidas=int((~conservar).sum()))
        medias_celda.append(residual.mean(axis=0, dtype=np.float64))
        suma_cuadrados += np.square(residual, dtype=np.float64).sum(axis=(0, 1))
        regimenes = {
            "RH <30 %": wrf[..., 0] < 30,
            "RH ≥90 %": wrf[..., 0] >= 90,
            "viento WRF ≥8 m/s": np.hypot(wrf[..., 2], wrf[..., 3]) >= 8,
        }
        for hora in range(24):
            horas = horas_utc == hora
            for banda in range(4):
                celdas = bandas == banda
                errores = residual[horas][:, celdas]
                for regimen, mascara in regimenes.items():
                    seleccion = mascara[horas][:, celdas]
                    muestra = errores[seleccion]
                    dias = int(seleccion.any(axis=1).sum())
                    if not muestra.size:
                        continue
                    medias = muestra.mean(axis=0, dtype=np.float64)
                    rmse = np.sqrt(np.square(muestra, dtype=np.float64).mean(axis=0))
                    for c, media, magnitud in zip(CANALES, medias, rmse):
                        estadisticas[(c, hora, banda + 1, regimen)][corte] = dict(
                            n=len(muestra), dias_utc=dias, media=float(media), rmse=float(magnitud))
        print(f"V14 causal · {corte} · {len(residual)} horas", flush=True)

    persistencia = []
    for i, (primera, segunda) in enumerate(zip(bloques, bloques[1:])):
        previas, siguientes = medias_celda[i:i + 2]
        correlaciones = {
            canal: float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None
            for canal, a, b in zip(CANALES, previas.T, siguientes.T)
        }
        compartidas = np.intersect1d(tiempos[primera["idx"]], tiempos[segunda["idx"]]).size
        persistencia.append(dict(desde=primera["corte"], hasta=segunda["corte"],
                                horas_compartidas_excluidas=int(compartidas), pearson=correlaciones))

    total_horas = sum(rango["horas"] for rango in rangos.values())
    escalas = dict(zip(CANALES, np.sqrt(suma_cuadrados / (total_horas * dem.size))))
    grupos, recurrentes = [], []
    for (canal, hora, banda, regimen), por_ventana in estadisticas.items():
        grupo = dict(canal=canal, hora_utc=hora, cuartil_dem=banda, regimen=regimen,
                     unidad=UNIDADES[canal], ventanas=por_ventana)
        grupos.append(grupo)
        medias = [v["media"] for v in por_ventana.values()
                  if v["n"] >= 30 and v["dias_utc"] >= 3]
        estables = max(sum(m > 0 for m in medias), sum(m < 0 for m in medias))
        if estables >= 4 and escalas[canal] > 0:
            media = float(np.median(medias))
            recurrentes.append(dict(grupo, media_mediana=media, ventanas_mismo_signo=estables,
                                    magnitud_relativa=float(abs(media) / escalas[canal])))
    recurrentes.sort(key=lambda grupo: (-grupo["magnitud_relativa"], -grupo["ventanas_mismo_signo"]))
    resultado = dict(
        base="v14", reconstruccion="CPU NumPy sobre cachés MPS", diferencia="WRF − V14",
        etapa="desarrollo reutilizado", checkpoint_sha256=BASE_SHA,
        referencia_sha256=sha256(referencia),
        datos_sha256={nombre: sha256(datos / nombre) for nombre in ("train.npz", "static.npz")},
        delta_skill_reconstruccion_max=float(max_error),
        ventanas=rangos, cuartiles_dem_m=cuartiles.tolist(),
        criterio_recurrencia=dict(ventanas_mismo_signo=4, minimo_celdas_hora=30, minimo_dias_utc=3,
                                  ranking="|mediana de las medias| / RMSE global del canal"),
        rmse_global=escalas, persistencia=persistencia, grupos=grupos, top_10=recurrentes[:10],
    )
    lineas = [
        "# Errores recurrentes de V14", "",
        "Residuos WRF − V14 de cinco ventanas causales de desarrollo. En cada bloque se "
        "conservan las horas anteriores al corte siguiente, así las 192 horas de junio 23 "
        "entran una sola vez. Los regímenes se definen con WRF y pueden coincidir.", "",
        "Se exige el mismo signo en al menos cuatro ventanas, con un mínimo de 30 observaciones "
        "celda-hora en tres días UTC por ventana. El orden usa la magnitud de la mediana de las "
        "medias, dividida por el RMSE global de su canal.", "",
        "## Diez patrones de mayor magnitud relativa", "",
    ]
    for i, grupo in enumerate(resultado["top_10"], 1):
        lineas.append(
            f"{i}. {grupo['canal']} a las {grupo['hora_utc']:02d} UTC, "
            f"cuartil {grupo['cuartil_dem']} de altitud, {grupo['regimen']}. "
            f"Residuo mediano {grupo['media_mediana']:+.2f} {grupo['unidad']} "
            f"({grupo['ventanas_mismo_signo']}/5 ventanas con el mismo signo)."
        )
    lineas.extend(["", "## Correlación de Pearson entre mapas de residuo medio", ""])
    for par in persistencia:
        canales = ", ".join(f"{c} {r:+.3f}" if r is not None else f"{c} sin variación"
                            for c, r in par["pearson"].items())
        lineas.append(f"- {par['desde'][:8]} → {par['hasta'][:8]} · "
                      f"{par['horas_compartidas_excluidas']} h solapadas retiradas del primer bloque · "
                      f"{canales}.")
    salida.mkdir(parents=True, exist_ok=True)
    _escribir(salida / "errores_recurrentes.json",
              json.dumps(resultado, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    _escribir(salida / "errores_recurrentes.md", "\n".join(lineas) + "\n")
    return resultado


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = parser.add_subparsers(dest="comando", required=True)
    comandos.add_parser("registrar", help="Incorpora los informes históricos disponibles")
    comandos.add_parser("diagnosticar", help="Calcula los patrones recurrentes de V14 en CPU")
    evaluar = comandos.add_parser("gate", help="Evalúa las comparaciones del registro")
    evaluar.add_argument("--candidato")
    evaluar.add_argument("--base")
    evaluar.add_argument("--run", help="ID de corrida o SHA-256 del informe")
    evaluar.add_argument("--epsilon", type=float, default=EPSILON)
    args = parser.parse_args()
    try:
        if args.comando == "registrar":
            print(f"{len(registrar())} tramos incorporados a {SALIDA / 'registro.jsonl'}")
        elif args.comando == "diagnosticar":
            resultado = diagnosticar()
            print(f"{len(resultado['top_10'])} patrones publicados en {SALIDA}")
        else:
            filas = [fila for fila in _leer_registro(SALIDA / "registro.jsonl")
                     if (not args.candidato or args.candidato == fila["candidato"])
                     and (not args.base or args.base == fila["base"])
                     and (not args.run or args.run in (fila["run_id"], fila["sha256"]))]
            decisiones = _decisiones(filas, args.epsilon)
            if not decisiones:
                parser.exit(1, "No hay comparaciones en el registro para esos filtros.\n")
            for (digest, candidato, base), decision in decisiones.items():
                print(json.dumps(dict(sha256=digest, candidato=candidato, base=base, **decision),
                                 ensure_ascii=False, allow_nan=False))
            return int(any(d["veredicto"] != "pasa_desarrollo" for d in decisiones.values()))
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
