"""Genera index.html y compositions/*.html del pitch a partir de la duración real de cada tramo de voz.

Uso: python3 construir.py   (lee assets/voz/NN.wav si existe; si no, usa la duración estimada)
"""
import json
import pathlib
import subprocess

RAIZ = pathlib.Path(__file__).parent
ESTIMADA = {"01": 24.3, "02": 33.0, "03": 27.0, "04": 33.9, "05": 51.3, "06": 28.3, "07": 18.0}
ENTRADA = 0.5  # la voz entra medio segundo después del corte
COLA = 1.1  # aire tras la última palabra


def duracion_voz(n):
    wav = RAIZ / "assets" / "voz" / f"{n}.wav"
    if not wav.exists():
        return None
    salida = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(wav)],
                            capture_output=True, text=True, check=True).stdout
    return float(salida)


def video(id_, src, inicio, dur, rate=1.0, extra=""):
    return (f'<video id="{id_}" class="clip" src="assets/demo/{src}.mp4" muted playsinline data-start="{inicio:.2f}" '
            f'data-duration="{dur:.2f}" data-playback-rate="{rate}" data-track-index="1" {extra}></video>')


ESTILO_BASE = """
.lienzo { position:absolute; inset:0; transform-origin:50% 45%; }
#root { position:absolute; inset:0; background:var(--crema); color:var(--tinta); font-family:var(--sans); overflow:hidden; }
.kicker { font:600 30px/1 var(--mono); letter-spacing:.14em; text-transform:uppercase; color:var(--verde); }
.titulo { font:600 84px/1.02 var(--serif); letter-spacing:-.01em; color:var(--bosque); }
.texto { font:400 34px/1.35 var(--sans); color:var(--tinta-suave); }
.ventana { position:absolute; border-radius:18px; overflow:hidden; background:#fff;
  box-shadow:0 30px 80px rgba(19,58,47,.22), 0 0 0 1px rgba(19,58,47,.12); }
.ventana video, .ventana img { position:absolute; left:0; top:0; width:100%; height:100%; object-fit:cover; }
.barra { position:absolute; left:0; right:0; top:0; height:40px; background:#e8ece4; border-bottom:1px solid rgba(19,58,47,.12);
  font:500 18px/40px var(--mono); color:#5a6b62; padding-left:96px; }
.barra::before { content:""; position:absolute; left:20px; top:14px; width:12px; height:12px; border-radius:50%;
  background:#d1d7cf; box-shadow:20px 0 #d1d7cf, 40px 0 #d1d7cf; }
.pantalla { position:absolute; left:0; right:0; top:40px; bottom:0; }
.nota { position:absolute; background:var(--bosque); color:#fff; border-radius:14px; padding:20px 26px;
  font:500 30px/1.3 var(--sans); box-shadow:0 16px 40px rgba(19,58,47,.3); }
.nota b { color:#b9e4c9; font-weight:700; }
"""


def escena(id_, dur, cuerpo, estilo, tweens):
    return f"""<template>
  <style>{ESTILO_BASE}{estilo}</style>
  <div id="root" data-composition-id="{id_}" data-width="1920" data-height="1080" data-duration="{dur:.2f}">
    <div id="{id_}-lienzo" class="lienzo">
{cuerpo}
    </div>
  </div>
  <script>
    const tl = gsap.timeline({{ paused: true }});
    tl.fromTo("#{id_}-lienzo", {{ scale: 1 }}, {{ scale: 1.03, duration: {dur:.2f}, ease: "none" }}, 0);
{tweens}
    window.__timelines["{id_}"] = tl;
  </script>
</template>
"""


def entra(sel, t, y=24, d=0.6):
    return f'    tl.fromTo("{sel}", {{ opacity: 0, y: {y} }}, {{ opacity: 1, y: 0, duration: {d}, ease: "power3.out" }}, {t:.2f});'


def sale(sel, t, d=0.4):
    return f'    tl.to("{sel}", {{ opacity: 0, duration: {d}, ease: "power2.in" }}, {t:.2f});'


def construir():
    voz = {n: duracion_voz(n) for n in ESTIMADA}
    largo = {n: (v if v else ESTIMADA[n]) for n, v in voz.items()}
    escenas = {}

    # 01 · Problema: título y la diferencia entre una celda GFS y las celdas de 3 km sobre el mapa real.
    v = largo["01"]; d = v + ENTRADA + COLA
    filas = "".join(f'<div class="fina" style="left:{c*12}px;top:{r*12}px"></div>' for r in range(9) for c in range(9))
    escenas["problema"] = (d, escena("problema", d, f"""
    <div id="p-marca" class="kicker" style="position:absolute;left:150px;top:150px">Machine Unlearning · IA PUCP 2026</div>
    <h1 id="p-titulo" class="titulo" style="position:absolute;left:150px;top:205px;font-size:150px">Cordillera</h1>
    <p id="p-sub" class="texto" style="position:absolute;left:150px;top:390px;width:640px">Pronóstico por parcela para decidir qué revisar primero antes de una madrugada fría.</p>
    <div id="p-mapa" class="ventana" style="left:1340px;top:120px;width:420px;height:840px">
      <img src="assets/capturas/mapa-tmin.png" alt="Mapa de temperatura mínima del visor Cordillera">
      <div id="p-gruesa" style="position:absolute;left:156px;top:300px;width:108px;height:108px;border:4px solid var(--rojo);background:rgba(181,69,47,.18)"></div>
      <div id="p-finas" style="position:absolute;left:156px;top:300px;width:108px;height:108px">{filas}</div>
    </div>
    <div id="p-leyenda" class="kicker" style="position:absolute;left:1340px;top:985px;width:420px">Temperatura mínima · Cordillera Blanca</div>
    <div id="p-n27" class="nota" style="left:820px;top:430px">GFS: una celda de <b>~27 km</b></div>
    <div id="p-n3" class="nota" style="left:820px;top:560px;background:var(--verde)">Cordillera: celdas de <b>3 km</b></div>
""", """
#p-finas .fina { position:absolute; width:12px; height:12px; border:1px solid rgba(255,255,255,.9); }
#p-leyenda { font-size:28px; letter-spacing:.06em; text-transform:none; }
""", "\n".join([
        f'    tl.fromTo("#p-titulo", {{ scale: 1.04 }}, {{ scale: 1, duration: 2.5, ease: "power2.out" }}, 0);', entra("#p-sub", 0.9),
        entra("#p-mapa", 1.4, 40, 0.9), entra("#p-leyenda", 1.8),
        f'    tl.fromTo("#p-gruesa", {{ opacity: 0, scale: 1.15 }}, {{ opacity: 1, scale: 1, duration: 0.6, ease: "power3.out" }}, {ENTRADA + v*0.62:.2f});',
        entra("#p-n27", ENTRADA + v * 0.62),
        f'    tl.fromTo("#p-finas .fina", {{ opacity: 0 }}, {{ opacity: 1, duration: 0.25, stagger: {{ each: 0.012, from: "center" }} }}, {ENTRADA + v*0.80:.2f});',
        entra("#p-n3", ENTRADA + v * 0.80),
    ])))

    # 02 · Modelo: un diagrama que crece cuando la voz nombra cada parte.
    v = largo["02"]; d = v + ENTRADA + COLA
    nodos = [
        ("m-n1", "Entrada", "GFS · 3 horas seguidas", "t−2, t−1, t · 17×13 celdas", 0.10),
        ("m-n2", "Núcleo", "Base regional + expertas", "U2–U5 y M1, promedio de 3 semillas", 0.40),
        ("m-n3", "Corrección", "Causal y combinador", "Pesos por canal y hora, aprendidos del pasado", 0.58),
        ("m-n4", "Salida", "Mapas de 3 km", "Humedad · Temperatura · Viento U, V · 70×35", 0.25),
    ]
    caja = "".join(f"""
    <div id="{i}" class="nodo" style="left:{150 + k*420}px"><div class="kicker">{a}</div><h3>{b}</h3><p>{c}</p></div>""" for k, (i, a, b, c, _) in enumerate(nodos))
    flechas = "".join(f'<div id="m-f{k}" class="flecha" style="left:{150 + k*420 + 372}px"></div>' for k in range(3))
    escenas["modelo"] = (d, escena("modelo", d, f"""
    <div id="m-kicker" class="kicker" style="position:absolute;left:150px;top:130px">El mismo modelo en Kaggle y en el visor</div>
    <h2 id="m-titulo" class="titulo" style="position:absolute;left:150px;top:180px;width:1500px">De 27 km a 3 km, con cuatro variables</h2>
    {caja}{flechas}
    <div id="m-visor" class="nota" style="left:150px;top:820px;width:1620px;background:var(--verde)">El visor ejecuta los mismos pesos con el GFS actual de <b>Open-Meteo</b> y muestra las horas de Lima.</div>
""", """
.nodo { position:absolute; top:400px; width:360px; height:330px; background:#fff; border-radius:18px; padding:30px;
  box-shadow:0 20px 50px rgba(19,58,47,.14), 0 0 0 1px rgba(19,58,47,.1); }
.nodo h3 { font:600 40px/1.1 var(--serif); color:var(--bosque); margin:22px 0 16px; }
.nodo p { font:400 29px/1.3 var(--sans); color:var(--tinta-suave); }
.flecha { position:absolute; top:555px; width:48px; height:4px; background:var(--verde); transform-origin:left center; }
.flecha::after { content:""; position:absolute; right:-4px; top:-8px; border-left:14px solid var(--verde); border-top:10px solid transparent; border-bottom:10px solid transparent; }
""", "\n".join(
        [entra("#m-kicker", 0.2), entra("#m-titulo", 0.35, 30, 0.8)]
        + [entra(f"#m-n{k+1}", ENTRADA + v * f) for k, (*_, f) in enumerate(sorted(nodos, key=lambda n: n[0]))]
        + [f'    tl.fromTo("#m-f{k}", {{ scaleX: 0 }}, {{ scaleX: 1, duration: 0.4, ease: "power2.out" }}, {ENTRADA + v * [0.38, 0.56, 0.62][k]:.2f});' for k in range(3)]
        + [entra("#m-visor", ENTRADA + v * 0.80)]
    )))

    # 03 · Demo helada: toma real del visor, sin cortes, con notas cortas.
    v = largo["03"]; d = max(v + ENTRADA + COLA, 9.67 + 23.73 + 0.6)
    escenas["helada"] = (d, escena("helada", d, f"""
    <div id="h-ventana" class="ventana" style="left:96px;top:70px;width:1728px;height:1012px">
      <div class="barra" data-layout-ignore>127.0.0.1:8000 · Cordillera</div>
      <div class="pantalla">
        {video("h-v1", "celda", 0.3, 9.67)}
        {video("h-v2", "helada", 9.97, 23.73)}
      </div>
    </div>
    <div id="h-n1" class="nota" style="left:150px;top:860px">1 · Elegimos una <b>celda</b> en el mapa</div>
    <div id="h-n2" class="nota" style="left:1120px;top:150px">2 · Preguntamos en <b>lenguaje natural</b></div>
    <div id="h-n3" class="nota" style="left:150px;top:860px">3 · La <b>tabla horaria</b> muestra cada valor</div>
""", "", "\n".join([
        entra("#h-ventana", 0, 30, 0.7),
        entra("#h-n1", 2.0), sale("#h-n1", 9.4),
        entra("#h-n2", 11.0), sale("#h-n2", 19.5),
        entra("#h-n3", 24.0), sale("#h-n3", d - 0.6),
    ])))

    # 04 · Demo viento, promedio y prioridad.
    v = largo["04"]; rv, rp = 1.4, 1.2
    tv, tp = 36.13 / rv, 14.83 / rp
    d = max(v + ENTRADA + COLA, tv + tp + 0.6)
    escenas["viento"] = (d, escena("viento", d, f"""
    <div id="w-ventana" class="ventana" style="left:96px;top:70px;width:1728px;height:1012px">
      <div class="barra" data-layout-ignore>127.0.0.1:8000 · Cordillera</div>
      <div class="pantalla">
        {video("w-v1", "viento", 0, tv, rv)}
        {video("w-v2", "prioridad", tv, tp, rp)}
      </div>
    </div>
    <div id="w-n1" class="nota" style="left:1120px;top:150px">Viento <b>mínimo</b> y <b>máximo</b> de mañana</div>
    <div id="w-n2" class="nota" style="left:1120px;top:150px">«¿y el promedio?» conserva <b>variable y periodo</b></div>
    <div id="w-n3" class="nota" style="left:150px;top:860px"><b>Priorizar heladas</b>: qué celda revisar primero</div>
""", "", "\n".join([
        entra("#w-ventana", 0, 30, 0.7),
        entra("#w-n1", 1.5), sale("#w-n1", tv * 0.55),
        entra("#w-n2", tv * 0.6), sale("#w-n2", tv - 0.3),
        entra("#w-n3", tv + 1.0), sale("#w-n3", d - 0.6),
    ])))

    # 05 · Método: el gate como una grilla de 12 tramos más el bloque independiente.
    v = largo["05"]; d = v + ENTRADA + COLA
    tramos = "".join(f'<div class="tramo" id="g-t{k}"><span>{k+1}</span></div>' for k in range(12))
    escenas["metodo"] = (d, escena("metodo", d, f"""
    <div id="g-kicker" class="kicker" style="position:absolute;left:150px;top:110px">Solo datos oficiales · validación causal</div>
    <h2 id="g-titulo" class="titulo" style="position:absolute;left:150px;top:160px;width:1600px">Una mejora tiene que ganar en todas partes</h2>
    <div id="g-grid" style="position:absolute;left:150px;top:360px;width:900px">{tramos}</div>
    <div id="g-reglas" style="position:absolute;left:1120px;top:360px;width:660px">
      <p id="g-r1" class="regla"><b>12 tramos</b> de validación: cada uno gana por más de 0,0005</p>
      <p id="g-r2" class="regla">Ningún canal ni extremo empeora más de <b>0,5 %</b>: humedad &lt;30 %, ≥90 % y viento ≥8 m/s</p>
      <p id="g-r3" class="regla">Un bloque de fechas <b>no usado</b> para ajustar</p>
      <p id="g-r4" class="regla">Si empata, se queda el <b>modelo anterior</b></p>
    </div>
    <div id="g-fallos" class="nota" style="left:150px;top:800px;width:900px;background:#fff;color:var(--tinta)">
      Publicamos lo que falla: <b style="color:var(--rojo)">pérdida de presión de vapor</b> rechazada · <b style="color:var(--rojo)">variante que perdió en abril</b> rechazada</div>
    <div id="g-comb" class="nota" style="left:1120px;top:800px;width:660px">Combinador: <b>pesos por canal y hora UTC</b>, aprendidos solo de periodos anteriores</div>
""", """
#g-grid { display:grid; grid-template-columns:repeat(6, 1fr); gap:18px; }
.tramo { height:150px; border-radius:14px; background:#fff; box-shadow:0 0 0 2px rgba(19,58,47,.15); position:relative; }
.tramo span { position:absolute; left:18px; top:14px; font:600 30px/1 var(--mono); color:var(--tinta-suave); }
.tramo::after { content:"✓"; position:absolute; right:18px; bottom:10px; font:700 56px/1 var(--sans); color:var(--verde); opacity:var(--ok, 0); }
.regla { font:400 32px/1.3 var(--sans); color:var(--tinta-suave); margin-bottom:26px; padding-left:26px; border-left:5px solid var(--verde); }
.regla b { color:var(--bosque); }
""", "\n".join(
        [entra("#g-kicker", 0.2), entra("#g-titulo", 0.35, 30, 0.8), entra("#g-grid", ENTRADA + v * 0.12)]
        + [f'    tl.fromTo(".tramo", {{ "--ok": 0, backgroundColor: "#ffffff" }}, {{ "--ok": 1, backgroundColor: "#e3f1e8", duration: 0.25, stagger: 0.12 }}, {ENTRADA + v*0.16:.2f});']
        + [entra(f"#g-r{k+1}", ENTRADA + v * f) for k, f in enumerate([0.14, 0.27, 0.48, 0.56])]
        + [entra("#g-fallos", ENTRADA + v * 0.64), entra("#g-comb", ENTRADA + v * 0.84)]
    )))

    # 06 · Reproducibilidad y límites: toma de capas a la izquierda, entregables a la derecha.
    v = largo["06"]; d = max(v + ENTRADA + COLA, 12.0)
    rate = round(max(21.2 / (d - 0.3), 0.5), 3)
    escenas["repro"] = (d, escena("repro", d, f"""
    <div id="r-ventana" class="ventana" style="left:96px;top:150px;width:1000px;height:600px">
      <div class="barra" data-layout-ignore>Variables y vistas del mapa</div>
      <div class="pantalla">{video("r-v1", "capas", 0.2, d - 0.3, rate)}</div>
    </div>
    <div id="r-lista" style="position:absolute;left:1170px;top:150px;width:650px">
      <div class="kicker">En el repositorio</div>
      <p id="r-1" class="item">Código, comandos y métricas por tramo</p>
      <p id="r-2" class="item">Notebook que reproduce el CSV de Kaggle y su <b>SHA-256</b></p>
      <p id="r-3" class="item"><code>python -m app.servidor --modelo v32</code></p>
      <p id="r-4" class="item">Corre en local: <b>Mac, Windows</b> y <b>iPad</b> en la misma red</p>
    </div>
    <div id="r-limite" class="nota" style="left:96px;top:820px;width:1724px;background:#fff;color:var(--tinta)">
      Límite: una celda representa <b style="color:var(--rojo)">3 km</b>. Sirve para priorizar una inspección; una parcela puntual puede diferir.</div>
""", """
.item { font:400 31px/1.3 var(--sans); color:var(--tinta-suave); margin-top:28px; }
.item b { color:var(--bosque); }
.item code { font:500 28px/1.4 var(--mono); background:var(--bosque); color:#e8f4ec; padding:8px 12px; border-radius:8px; }
""", "\n".join(
        [entra("#r-ventana", 0, 30, 0.7), entra("#r-lista .kicker", 0.4)]
        + [entra(f"#r-{k+1}", ENTRADA + v * f) for k, f in enumerate([0.02, 0.15, 0.36, 0.42])]
        + [entra("#r-limite", ENTRADA + v * 0.66)]
    )))

    # 07 · Cierre.
    v = largo["07"]; d = v + ENTRADA + 2.4
    escenas["cierre"] = (d, escena("cierre", d, """
    <div id="c-fondo" style="position:absolute;inset:0;background:var(--bosque)"></div>
    <div id="c-dato" style="position:absolute;left:150px;top:230px">
      <div class="kicker" style="color:#9fd3b4">Tablero público de Kaggle · mejor envío final</div>
      <div id="c-num" style="font:600 190px/1 var(--serif);color:#fff;margin-top:24px">0,51058</div>
      <div style="font:400 28px/1.4 var(--sans);color:#cfe3d7;margin-top:18px">Skill score público (≈30 % de los días del test). El privado decide el resultado.</div>
    </div>
    <h2 id="c-frase" style="position:absolute;left:150px;top:660px;width:1500px;font:600 72px/1.1 var(--serif);color:#fff">Qué parcela revisar primero, y a qué hora.</h2>
    <div id="c-firma" style="position:absolute;left:150px;top:880px;font:500 28px/1.4 var(--mono);color:#9fd3b4">Cordillera · Machine Unlearning · github.com/TheAlejo160/Hackathon-IA-PUCP-2026</div>
""", "", "\n".join([
        entra("#c-dato", 0.3, 30, 0.8), entra("#c-frase", ENTRADA + v * 0.5, 30, 0.8), entra("#c-firma", ENTRADA + v * 0.75),
    ])))

    orden = ["problema", "modelo", "helada", "viento", "metodo", "repro", "cierre"]
    num = dict(zip(orden, ["01", "02", "03", "04", "05", "06", "07"]))
    comp = RAIZ / "compositions"; comp.mkdir(exist_ok=True)
    hosts, audios, t = [], [], 0.0
    for k, nombre in enumerate(orden):
        dur, html = escenas[nombre]
        (comp / f"{nombre}.html").write_text(html)
        hosts.append(f'      <div id="{nombre}" data-composition-id="{nombre}" data-composition-src="compositions/{nombre}.html" '
                     f'data-start="{t:.2f}" data-duration="{dur:.2f}" data-track-index="1" data-track-kind="graphics" '
                     f'data-width="1920" data-height="1080" style="z-index:{k+1}"></div>')
        if voz[num[nombre]]:
            audios.append(f'      <audio id="voz-{num[nombre]}" class="clip" src="assets/voz/{num[nombre]}.wav" data-start="{t + ENTRADA:.2f}" '
                          f'data-duration="{voz[num[nombre]]:.2f}" data-track-index="2" data-volume="1"></audio>')
        t += dur
    total = t
    (RAIZ / "index.html").write_text(f"""<!doctype html>
<html lang="es">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=1920, height=1080" />
    <script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>
    <style>
      :root {{
        --bosque: #133a2f; --verde: #1f6f4a; --crema: #f3f5ef; --rojo: #b5452f; --azul: #2b5fa8;
        --tinta: #16241e; --tinta-suave: #3f5249;
        --serif: "EB Garamond", serif; --sans: "Inter", sans-serif; --mono: "IBM Plex Mono", monospace;
      }}
      * {{ margin: 0; padding: 0; box-sizing: border-box; }}
      html, body {{ margin: 0; width: 1920px; height: 1080px; overflow: hidden; background: var(--crema); }}
    </style>
  </head>
  <body>
    <div id="root" data-composition-id="main" data-start="0" data-duration="{total:.2f}" data-width="1920" data-height="1080">
{chr(10).join(hosts)}
{chr(10).join(audios)}
    </div>
    <script>
      const tl = gsap.timeline({{ paused: true }});
      window.__timelines["main"] = tl;
    </script>
  </body>
</html>
""")
    print(json.dumps({"total_s": round(total, 2), "voz": voz, "escenas": {n: round(escenas[n][0], 2) for n in orden}}))


if __name__ == "__main__":
    construir()
