const id = nombre => document.getElementById(nombre);
const formato = new Intl.DateTimeFormat("es-PE", {
  timeZone: "America/Lima", day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
const soloHora = new Intl.DateTimeFormat("es-PE", {
  timeZone: "America/Lima", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
const diaLima = new Intl.DateTimeFormat("en-CA", { timeZone: "America/Lima" });
// Estado visible: nivel = cargando | ok | aviso | error. Un error se anuncia de inmediato y ofrece reintentar.
function estado(texto, nivel = "ok", reintento = false) {
  id("estado").textContent = texto;
  id("estado").setAttribute("aria-live", nivel === "error" ? "assertive" : "polite");
  id("barra-estado").dataset.nivel = nivel;
  id("reintentar").hidden = !reintento;
}
const cuando = ms => {
  const mismoDia = diaLima.format(ms) === diaLima.format(Date.now());
  return mismoDia ? `a las ${soloHora.format(ms)}` : `el ${formato.format(ms).replace(", ", " a las ")}`;
};
const numero = new Intl.NumberFormat("es-PE", { maximumFractionDigits: 1 });
const fecha = hora => new Date(`${hora.slice(0, 4)}-${hora.slice(4, 6)}-${hora.slice(6, 8)}T${hora.slice(8)}:00:00Z`);
const canvas = id("mapa");
const ctx = canvas.getContext("2d");
let grilla;
let controlador;
let ultima;
let contextoActivo;
let espera;
let seguir = true;
let temporizador;
let claveMapa;
let claveResultado;
let datosMapa;
let puntero;
let filaMapa;
let columnaMapa;
let moverFrame;
let teclado;

const operacionesMapa = { min: "mínimo", max: "máximo", media: "promedio" };
const diaLocal = momento => {
  // El calendario del reto usa UTC−5 todo el año.
  return new Date(momento.getTime() - 5 * 3600000).toISOString().slice(0, 10);
};

function dibujar(datos) {
  const plano = datos.mapa.flat();
  const min = Math.min(...plano);
  const max = Math.max(...plano);
  const ancho = canvas.width / grilla.lons.length;
  const alto = canvas.height / grilla.lats.length;
  const temp = datos.unidad === "°C";
  const medio = temp && min < 0 && max > 0 ? 0 : (min + max) / 2;
  const colores = [[32, 86, 140], [233, 233, 203], [166, 59, 32]];
  datos.mapa.forEach((fila, r) => fila.forEach((valor, c) => {
    const lado = valor < medio ? 0 : 1;
    const rango = lado === 0 ? medio - min : max - medio;
    const t = rango ? (valor - (lado === 0 ? min : medio)) / rango : 0;
    const rgb = colores[lado].map((n, i) => Math.round(n + t * (colores[lado + 1][i] - n)));
    ctx.fillStyle = `rgb(${rgb.join(",")})`;
    ctx.fillRect(c * ancho, canvas.height - (r + 1) * alto, ancho, alto);
  }));
  id("variable").textContent = datos.titulo;
  id("mapa-vacio").hidden = true;
  id("leyenda").hidden = false;
  id("leyenda-titulo").textContent = `${datos.titulo} (${datos.unidad}): azul = valores bajos, rojo = valores altos`;
  id("leyenda").style.setProperty("--medio", `${max > min ? (medio - min) / (max - min) * 100 : 50}%`);
  id("leyenda-menor").textContent = `${numero.format(min)} ${datos.unidad}`;
  id("leyenda-mayor").textContent = `${numero.format(max)} ${datos.unidad}`;
}

function mostrar(datos) {
  id("resultado").hidden = false;
  id("resultado-titulo").textContent = datos.regional ? datos.titulo + " de toda la grilla" : datos.titulo;
  id("valor").textContent = `${numero.format(datos.extremo)} ${datos.unidad}`;
  const inicio = formato.format(fecha(datos.tiempos[0]));
  const fin = formato.format(fecha(datos.tiempos.at(-1)));
  const cantidad = datos.tiempos.length;
  let diagnostico = "";
  let nivel = "";
  if (datos.tema === "helada") {
    diagnostico = datos.helada ? "Atención: hay riesgo de helada. La temperatura prevista baja de 0 °C." : "Sin helada. La temperatura prevista se mantiene en 0 °C o más.";
    nivel = datos.helada ? "atencion" : "normal";
  } else if (datos.umbral) {
    const { signo, valor, horas } = datos.umbral;
    const condicion = `${signo} ${numero.format(valor)} ${datos.unidad}`;
    diagnostico = horas.length
      ? `Atención. Se cumple ${condicion} en ${horas.length} de ${cantidad} horas. Primera: ${formato.format(fecha(horas[0]))}.`
      : `Ninguna de las ${cantidad} horas cumple ${condicion}.`;
  }
  if (!nivel && datos.umbral) nivel = datos.umbral.horas.length ? "atencion" : "normal";
  id("diagnostico").textContent = diagnostico;
  id("diagnostico").dataset.nivel = nivel;
  id("detalle").textContent = [datos.hora && formato.format(fecha(datos.hora)), `Celda ${datos.celda.join(", ")}`, `${numero.format(datos.altitud)} m s. n. m.`].filter(Boolean).join(" · ");
  id("periodo").textContent = cantidad === 1 ? "1 hora disponible · Lima" : `${cantidad} horas disponibles · ${inicio} – ${fin} (Lima)`;
  const otros = [
    ...datos.resultados.slice(1).map(r => ({ ...r, unidad: datos.unidad })),
    ...datos.otros_campos.flatMap(campo => campo.resultados.map(r => ({
      ...r, unidad: campo.unidad, horas: campo.tiempos.length,
    }))),
  ].map(r => {
    const li = document.createElement("li");
    const cuando = r.hora ? formato.format(fecha(r.hora)) : r.horas ? `${r.horas} horas` : "";
    li.textContent = `${r.titulo}: ${numero.format(r.extremo)} ${r.unidad}${cuando ? " · " + cuando : ""}`;
    return li;
  });
  id("adicionales").replaceChildren(...otros);
  id("adicionales").hidden = !otros.length;
  const priorizar = datos.accion === "priorizar_helada";
  id("prioridad").hidden = !priorizar;
  id("prioridad-estado").textContent = datos.prioridades.length
    ? "Orden por primera hora bajo 0 °C y temperatura mínima."
    : "Ninguna celda baja de 0 °C en el periodo consultado.";
  const celdas = datos.prioridades.map(p => {
    const li = document.createElement("li");
    const boton = document.createElement("button");
    boton.type = "button";
    const lat = grilla.lats[p.fila].toFixed(4);
    const lon = grilla.lons[p.columna].toFixed(4);
    boton.textContent = `${formato.format(fecha(p.inicio))} · ${numero.format(p.minima)} °C · ${p.horas} h bajo 0 °C · ${lat}, ${lon}`;
    boton.addEventListener("click", () => {
      moverMarcador(p.fila, p.columna);
      confirmarCelda();
    });
    li.append(boton);
    return li;
  });
  id("prioridad-celdas").replaceChildren(...celdas);
  id("tabla-unidad").textContent = datos.unidad;
  id("horas").replaceChildren(...datos.tiempos.map((hora, i) => {
    const fila = document.createElement("tr");
    fila.insertCell().textContent = formato.format(fecha(hora));
    fila.insertCell().textContent = numero.format(datos.serie[i]);
    return fila;
  }));
  const mapa = [datos.actualizado, datos.titulo, datos.tiempos[0], datos.tiempos.at(-1)].join("|");
  if (mapa !== claveMapa) dibujar(datos);
  claveMapa = mapa;
  datosMapa = datos;
  id("capa").value = datos.variable;
  id("medida").value = datos.operacion;
  id("selector-hora").hidden = datos.operacion !== "hora";
  id("hora-mapa").replaceChildren(...datos.horas_disponibles.map(hora => {
    const opcion = document.createElement("option");
    opcion.value = hora;
    opcion.textContent = formato.format(fecha(hora));
    return opcion;
  }));
  if (datos.hora) id("hora-mapa").value = datos.hora;
  if (puntero === undefined && !teclado) moverMarcador(datos.fila, datos.columna);
  if (datos.regional) {
    id("latitud").value = datos.celda[0].toFixed(4);
    id("longitud").value = datos.celda[1].toFixed(4);
  }
}

async function escuchar(version) {
  espera?.abort();
  if (document.hidden || !seguir) return;
  const peticion = new AbortController();
  espera = peticion;
  try {
    const r = await fetch("/api/cambios?" + new URLSearchParams({ version }), { signal: peticion.signal });
    if (espera !== peticion || document.hidden) return;
    if (r.status === 204) {
      temporizador = setTimeout(() => escuchar(version), 250);
    } else if (r.ok) {
      consultar(true);
    } else {
      programar(30000);
    }
  } catch (error) {
    if (error.name !== "AbortError" && espera === peticion) {
      estado("Conexión interrumpida. Se conserva el pronóstico y se reintenta en 10 s.", "aviso", true);
      programar(10000);
    }
  }
}

function programar(ms) {
  clearTimeout(temporizador);
  if (!document.hidden) temporizador = setTimeout(() => consultar(true), ms);
}

async function consultar(automatica = false, seleccion = null) {
  clearTimeout(temporizador);
  if (automatica && (!ultima || controlador || document.hidden)) return;
  if (automatica && (puntero !== undefined || teclado)) {
    programar(1000);
    return;
  }
  if (!automatica) {
    clearTimeout(teclado);
    teclado = null;
  }
  espera?.abort();
  espera = null;
  seguir = true;
  controlador?.abort();
  const actual = new AbortController();
  controlador = actual;
  const q = seleccion ?? (automatica ? ultima : new URLSearchParams({
    lat: id("latitud").value, lon: id("longitud").value, q: id("pregunta").value,
  }));
  if (!seleccion && !automatica && contextoActivo) q.set("contexto", contextoActivo);
  if (!automatica) {
    estado("Consultando el pronóstico…", "cargando");
    id("formulario").setAttribute("aria-busy", "true");
    id("consultar").disabled = true;
    id("consultar").textContent = "Consultando…";
  }
  try {
    const respuesta = await fetch(`/api/pronostico?${q}`, { signal: actual.signal });
    const datos = await respuesta.json();
    if (controlador !== actual) return;
    if (!respuesta.ok) throw Object.assign(new Error(datos.error), { status: respuesta.status });
    ultima = new URLSearchParams(q);
    contextoActivo = datos.contexto;
    const clave = [q.toString(), datos.actualizado, datos.tiempos[0], datos.tiempos.at(-1)].join("|");
    if (clave !== claveResultado) mostrar(datos);
    claveResultado = clave;
    const desde = cuando(datos.actualizado * 1000);
    if (datos.origen === "actualizando") {
      estado(`Actualizando GFS. Mientras tanto se muestra el pronóstico ${desde} (Lima).`, "cargando");
    } else if (datos.origen === "caché sin actualizar") {
      estado(`No se pudo descargar GFS nuevo. Se muestra el pronóstico ${desde} (Lima) y se cambiará solo cuando haya datos nuevos.`, "aviso");
    } else {
      estado(`Pronóstico actualizado ${desde} (Lima). Se renueva solo.`, "ok");
    }
    escuchar(datos.version);
  } catch (error) {
    if (controlador !== actual || error.name === "AbortError") return;
    const reintenta = !error.status || error.status >= 500;
    const mensaje = error instanceof TypeError ? "Sin conexión con el servidor. Revisa la red."
      : error.message || "El servidor no pudo responder.";
    estado(mensaje + (claveResultado ? " Se conserva el resultado anterior." : "")
      + (reintenta ? " Se reintentará en 2 minutos." : " Corrige los datos y consulta de nuevo."), "error", true);
    if (reintenta) {
      ultima = q;
      programar(120000);
    } else {
      seguir = false;
    }
  } finally {
    if (controlador === actual) {
      controlador = null;
      id("formulario").removeAttribute("aria-busy");
      id("consultar").disabled = false;
      id("consultar").textContent = "Consultar pronóstico";
    }
  }
}

document.addEventListener("visibilitychange", () => {
  clearTimeout(temporizador);
  if (document.hidden) {
    espera?.abort();
    espera = null;
  } else if (ultima && seguir) consultar(true);
});

id("reintentar").addEventListener("click", () => {
  if (grilla) id("formulario").requestSubmit();
  else cargarGrilla();
});
id("formulario").addEventListener("submit", e => {
  e.preventDefault();
  if (grilla) consultar();
});
document.querySelectorAll("[data-pregunta]").forEach(boton => {
  boton.addEventListener("click", () => {
    id("pregunta").value = boton.dataset.pregunta;
    id("formulario").requestSubmit();
  });
});
function moverMarcador(fila, columna) {
  filaMapa = fila;
  columnaMapa = columna;
  const marcador = id("marcador");
  marcador.style.left = `${100 * (columna + .5) / grilla.lons.length}%`;
  marcador.style.top = `${100 * (1 - (fila + .5) / grilla.lats.length)}%`;
  marcador.hidden = false;
  const lat = grilla.lats[fila].toFixed(4);
  const lon = grilla.lons[columna].toFixed(4);
  id("valor-mapa").textContent = `${numero.format(datosMapa.mapa[fila][columna])} ${datosMapa.unidad}`;
  id("coordenadas-mapa").textContent = `${lat}, ${lon}`;
  id("lectura-mapa").hidden = false;
}

function celdaDelPuntero({ clientX, clientY }) {
  const rect = canvas.getBoundingClientRect();
  const limitar = (n, total) => Math.max(0, Math.min(total - 1, n));
  const columna = limitar(Math.floor((clientX - rect.left) / rect.width * grilla.lons.length), grilla.lons.length);
  const desdeNorte = limitar(Math.floor((clientY - rect.top) / rect.height * grilla.lats.length), grilla.lats.length);
  return [grilla.lats.length - 1 - desdeNorte, columna];
}

function confirmarCelda() {
  if (!datosMapa || !ultima) return;
  const lat = grilla.lats[filaMapa].toFixed(4);
  const lon = grilla.lons[columnaMapa].toFixed(4);
  id("latitud").value = lat;
  id("longitud").value = lon;
  const q = new URLSearchParams(ultima);
  if (datosMapa.regional || datosMapa.accion === "priorizar_helada") {
    const pregunta = datosMapa.contexto;
    q.set("q", pregunta);
    q.delete("contexto");
  }
  q.set("lat", lat);
  q.set("lon", lon);
  consultar(false, q);
}

canvas.addEventListener("pointerdown", e => {
  if (!datosMapa || puntero !== undefined || e.button !== 0) return;
  clearTimeout(teclado);
  teclado = null;
  puntero = e.pointerId;
  canvas.setPointerCapture(puntero);
  moverMarcador(...celdaDelPuntero(e));
});
canvas.addEventListener("pointermove", e => {
  if (e.pointerId !== puntero) return;
  cancelAnimationFrame(moverFrame);
  moverFrame = requestAnimationFrame(() => moverMarcador(...celdaDelPuntero(e)));
});
canvas.addEventListener("pointerup", e => {
  if (e.pointerId !== puntero) return;
  cancelAnimationFrame(moverFrame);
  moverMarcador(...celdaDelPuntero(e));
  puntero = undefined;
  confirmarCelda();
});
canvas.addEventListener("lostpointercapture", e => {
  if (e.pointerId !== puntero) return;
  cancelAnimationFrame(moverFrame);
  puntero = undefined;
  moverMarcador(datosMapa.fila, datosMapa.columna);
});
canvas.addEventListener("keydown", e => {
  const delta = { ArrowUp: [1, 0], ArrowDown: [-1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key];
  if (!datosMapa || !delta) return;
  e.preventDefault();
  moverMarcador(Math.max(0, Math.min(grilla.lats.length - 1, filaMapa + delta[0])),
                 Math.max(0, Math.min(grilla.lons.length - 1, columnaMapa + delta[1])));
  clearTimeout(teclado);
  teclado = setTimeout(() => {
    teclado = null;
    confirmarCelda();
  }, 220);
});

function cambiarCapa() {
  if (!datosMapa) return;
  const variable = id("capa").value;
  const medida = id("medida").value;
  const porHora = medida === "hora";
  id("selector-hora").hidden = !porHora;
  const tiempo = id("hora-mapa").value || datosMapa.horas_disponibles[0];
  const momento = fecha(tiempo);
  const dias = Math.round((Date.parse(diaLocal(momento)) - Date.parse(datosMapa.hoy_lima)) / 86400000);
  const dia = ["hoy", "mañana", "pasado mañana"][dias] ?? "";
  const hora = (momento.getUTCHours() + 19) % 24;
  const pregunta = porHora ? `${variable} ${dia} a las ${hora}:00`
    : `${variable} ${operacionesMapa[medida]}`;
  const q = new URLSearchParams({ lat: id("latitud").value, lon: id("longitud").value, q: pregunta });
  consultar(false, q);
}
for (const campo of ["capa", "medida", "hora-mapa"]) id(campo).addEventListener("change", cambiarCapa);

function cargarGrilla() {
  estado("Cargando el mapa…", "cargando");
  return fetch("/api/grilla").then(r => {
    if (!r.ok) throw new Error();
    return r.json();
  }).then(datos => {
  grilla = datos;
  for (const [campo, valores] of [["latitud", datos.lats], ["longitud", datos.lons]]) {
    id(campo).min = valores[0].toFixed(4);
    id(campo).max = valores[valores.length - 1].toFixed(4);
    id(campo).value = valores[Math.floor(valores.length / 2)].toFixed(4);
  }
  id("rango").textContent = `Latitud de ${id("latitud").min} a ${id("latitud").max}. Longitud de ${id("longitud").min} a ${id("longitud").max}.`;
  consultar();
  }).catch(() => estado("No se pudo cargar el mapa. Revisa la conexión y toca Reintentar.", "error", true));
}
cargarGrilla();
