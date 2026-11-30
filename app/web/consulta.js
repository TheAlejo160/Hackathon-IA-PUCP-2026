const id = nombre => document.getElementById(nombre);
const formato = new Intl.DateTimeFormat("es-PE", {
  timeZone: "America/Lima", dateStyle: "short", timeStyle: "short",
});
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
  const x = (datos.columna + .5) * ancho;
  const y = canvas.height - (datos.fila + .5) * alto;
  ctx.beginPath();
  ctx.arc(x, y, 8, 0, 2 * Math.PI);
  ctx.lineWidth = 5;
  ctx.strokeStyle = "#fff";
  ctx.stroke();
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#12382d";
  ctx.stroke();
  id("variable").textContent = datos.titulo;
  id("leyenda").hidden = false;
  id("leyenda").style.setProperty("--medio", `${max > min ? (medio - min) / (max - min) * 100 : 50}%`);
  id("leyenda-menor").textContent = `${numero.format(min)} ${datos.unidad}`;
  id("leyenda-mayor").textContent = `${numero.format(max)} ${datos.unidad}`;
}

function mostrar(datos) {
  id("resultado").hidden = false;
  id("resultado-titulo").textContent = datos.titulo;
  id("valor").textContent = `${numero.format(datos.extremo)} ${datos.unidad}`;
  const inicio = formato.format(fecha(datos.tiempos[0]));
  const fin = formato.format(fecha(datos.tiempos.at(-1)));
  const cantidad = datos.tiempos.length;
  let diagnostico = "";
  if (datos.tema === "helada") {
    diagnostico = datos.helada ? "La temperatura prevista baja de 0 °C." : "La temperatura prevista se mantiene en 0 °C o más.";
  } else if (datos.umbral) {
    const { signo, valor, horas } = datos.umbral;
    const condicion = `${signo} ${numero.format(valor)} ${datos.unidad}`;
    diagnostico = horas.length
      ? `Sí. Se cumple ${condicion} en ${horas.length} de ${cantidad} horas. Primera: ${formato.format(fecha(horas[0]))}.`
      : `Ninguna de las ${cantidad} horas cumple ${condicion}.`;
  }
  id("diagnostico").textContent = diagnostico;
  id("detalle").textContent = [datos.hora && formato.format(fecha(datos.hora)), `Celda ${datos.celda.join(", ")}`].filter(Boolean).join(" · ");
  id("periodo").textContent = cantidad === 1 ? "1 hora disponible · Lima" : `${cantidad} horas disponibles · ${inicio} – ${fin} (Lima)`;
  const otros = datos.resultados.slice(1).map(r => {
    const li = document.createElement("li");
    li.textContent = `${r.titulo}: ${numero.format(r.extremo)} ${datos.unidad}${r.hora ? " · " + formato.format(fecha(r.hora)) : ""}`;
    return li;
  });
  id("adicionales").replaceChildren(...otros);
  id("adicionales").hidden = !otros.length;
  id("tabla-unidad").textContent = datos.unidad;
  id("horas").replaceChildren(...datos.tiempos.map((hora, i) => {
    const fila = document.createElement("tr");
    fila.insertCell().textContent = formato.format(fecha(hora));
    fila.insertCell().textContent = numero.format(datos.serie[i]);
    return fila;
  }));
  const mapa = [datos.actualizado, datos.titulo, ...datos.celda, datos.tiempos[0], datos.tiempos.at(-1)].join("|");
  if (mapa !== claveMapa) dibujar(datos);
  claveMapa = mapa;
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
      id("estado").textContent = "Conexión interrumpida. Se conserva el pronóstico mientras se reintenta.";
      programar(10000);
    }
  }
}

function programar(ms) {
  clearTimeout(temporizador);
  if (!document.hidden) temporizador = setTimeout(() => consultar(true), ms);
}

async function consultar(automatica = false) {
  clearTimeout(temporizador);
  if (automatica && (!ultima || controlador || document.hidden)) return;
  espera?.abort();
  espera = null;
  seguir = true;
  controlador?.abort();
  const actual = new AbortController();
  controlador = actual;
  const q = automatica ? ultima : new URLSearchParams({
    lat: id("latitud").value, lon: id("longitud").value, q: id("pregunta").value,
  });
  if (!automatica && contextoActivo) q.set("contexto", contextoActivo);
  if (!automatica) {
    id("estado").removeAttribute("data-aviso");
    id("estado").textContent = "Consultando el pronóstico…";
    id("formulario").setAttribute("aria-busy", "true");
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
    const descarga = formato.format(datos.actualizado * 1000);
    const estado = datos.origen === "actualizando" ? "Actualizando GFS. Se muestra el último pronóstico disponible."
      : datos.origen === "caché sin actualizar" ? "GFS pendiente. Se muestra el último pronóstico disponible."
      : "Actualización automática activa.";
    id("estado").textContent = `${estado} Descarga: ${descarga} (Lima).`;
    id("estado").toggleAttribute("data-aviso", datos.origen === "caché sin actualizar");
    escuchar(datos.version);
  } catch (error) {
    if (controlador !== actual || error.name === "AbortError") return;
    const mensaje = error instanceof TypeError ? "Sin conexión con el servidor." : error.message;
    id("estado").textContent = mensaje + (claveResultado ? " Se conserva el resultado anterior." : "");
    id("estado").setAttribute("data-aviso", "");
    if (!error.status || error.status >= 500) {
      ultima = q;
      programar(120000);
    } else {
      seguir = false;
    }
  } finally {
    if (controlador === actual) {
      controlador = null;
      id("formulario").removeAttribute("aria-busy");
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
canvas.addEventListener("click", e => {
  if (!grilla) return;
  const rect = canvas.getBoundingClientRect();
  const col = Math.min(grilla.lons.length - 1, Math.floor((e.clientX - rect.left) / rect.width * grilla.lons.length));
  const fila = Math.max(0, grilla.lats.length - 1 - Math.floor((e.clientY - rect.top) / rect.height * grilla.lats.length));
  id("latitud").value = grilla.lats[fila].toFixed(4);
  id("longitud").value = grilla.lons[col].toFixed(4);
  id("formulario").requestSubmit();
});

fetch("/api/grilla").then(r => r.json()).then(datos => {
  grilla = datos;
  for (const [campo, valores] of [["latitud", datos.lats], ["longitud", datos.lons]]) {
    id(campo).min = valores[0].toFixed(4);
    id(campo).max = valores[valores.length - 1].toFixed(4);
    id(campo).value = valores[Math.floor(valores.length / 2)].toFixed(4);
  }
  consultar();
}).catch(() => { id("estado").textContent = "No se pudo cargar la grilla. Recarga la página."; });
