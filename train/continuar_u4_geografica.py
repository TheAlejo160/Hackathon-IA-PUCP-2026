"""Encadena el diagnóstico de V18, el piloto U4 y su publicación agregada."""
import argparse
import fcntl
import json
import subprocess
import sys
from pathlib import Path

from train.diagnosticar_v18 import diagnosticar
from train.experimento_u4_geografica import BASE, DESTINO
from train.experimento_v18_bagging import ROOT, _guardar_json, _leer_json

INDICE = Path("salidas/progreso_u4_geografica.json")
METRICAS = ("skill", "rmse", "sesgo", "extremos")


def git(*args, salida=False):
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, text=True, capture_output=salida,
    ).stdout


def publicar(reporte, etapa):
    publico = ROOT / INDICE
    if git("branch", "--show-current", salida=True).strip() != "main":
        raise RuntimeError("La publicación de métricas requiere la rama main.")
    if git("status", "--porcelain", "--untracked-files=no", salida=True).strip():
        raise RuntimeError("Hay otros cambios locales. El resultado original está guardado en salidas/.")
    historial = json.loads(publico.read_text(encoding="utf-8")) if publico.exists() else {}
    filas = []
    for fila in reporte["detalle"]:
        publicable = {k: fila[k] for k in ("corte", "tramo", "horas", "delta_skill")}
        candidatos = ("v17", "v18", "u4_geografica", "u5_sin_rapidez", "u5_vectorial", "u5_vectorial_gfs",
                      "u5_rh_seca", "u5_termodinamica", "u5_temporal_uniforme")
        for candidato in candidatos:
            if candidato in fila:
                publicable[candidato] = {m: fila[candidato][m] for m in METRICAS}
        if "delta_geo_vs_v18" in fila:
            publicable["delta_geo_vs_v18"] = fila["delta_geo_vs_v18"]
        if "delta_u5_vs_v18" in fila:
            publicable["delta_u5_vs_v18"] = fila["delta_u5_vs_v18"]
        filas.append(publicable)
    historial[etapa] = {
        "etapa": reporte.get("etapa", "desarrollo reutilizado"),
        "referencia_v18_sha256": reporte["referencia_v18_sha256"],
        "cortes": reporte["cortes"],
        "detalle": filas,
    }
    if "resumen" in reporte:
        claves = ("piloto", "tramos_medidos", "epsilon", "regresion_relativa_maxima",
                  "holdout_independiente_medido", "git", "segundos", "factor_geo", "umbral_gfs_ms", "peso_rh_seca",
                  "objetivo", "peso_temporal")
        historial[etapa]["resumen"] = {k: reporte["resumen"][k] for k in claves if k in reporte["resumen"]}
    _guardar_json(publico, historial)
    git("add", "--", str(INDICE))
    cambios = git("diff", "--cached", "--name-only", salida=True).splitlines()
    if cambios:
        if cambios != [str(INDICE)]:
            raise RuntimeError("El índice Git incluye otros archivos. Se conserva para revisión.")
        git("diff", "--cached", "--check")
        git("commit", "-m", f"exp: registrar resultados de {etapa}", "--", str(INDICE))
    git("push", "origin", "main")


def continuar(base, destino, publicar_main):
    destino.mkdir(parents=True, exist_ok=True)
    with (destino / ".continuar.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (base / ".ejecucion.lock").open("a") as espera:
            print("Esperando la referencia causal de V18.", flush=True)
            fcntl.flock(espera, fcntl.LOCK_SH)
            registro = _leer_json(base / "resultados_v18.json")
            if registro["resumen"]["estado"] != "medido":
                raise RuntimeError("La referencia V18 no terminó correctamente.")
            control = diagnosticar(ROOT / "data", base, destino / "diagnostico_v18.json")
        fallos_publicacion = []
        if publicar_main:
            try:
                publicar(control, "comparación V17–V18")
            except (RuntimeError, subprocess.CalledProcessError) as error:
                fallos_publicacion.append(str(error))
                print(f"Publicación pendiente: {error}", flush=True)
        informe = destino / "resultados_u4_geografica.json"
        if not informe.exists():
            subprocess.run(
                [sys.executable, "-u", "-m", "train.experimento_u4_geografica",
                 "--base", str(base), "--destino", str(destino)], cwd=ROOT, check=True,
            )
        if publicar_main:
            try:
                publicar(_leer_json(informe), "piloto U4 geográfica")
            except (RuntimeError, subprocess.CalledProcessError) as error:
                fallos_publicacion.append(str(error))
        if fallos_publicacion:
            raise RuntimeError("Publicación pendiente. " + " | ".join(fallos_publicacion))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--destino", type=Path, default=DESTINO)
    parser.add_argument("--publicar-main", action="store_true")
    args = parser.parse_args()
    continuar(args.base.resolve(), args.destino.resolve(), args.publicar_main)
