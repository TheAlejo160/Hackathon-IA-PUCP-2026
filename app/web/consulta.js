const id = nombre => document.getElementById(nombre);
const formato = new Intl.DateTimeFormat("es-PE", {
  timeZone: "America/Lima", dateStyle: "short", timeStyle: "short",
});
const numero = new Intl.NumberFormat("es-PE", { maximumFractionDigits: 1 });
const fecha = hora => new Date(`${hora.slice(0, 4)}-${hora.slice(4, 6)}-${hora.slice(6, 8)}T${hora.slice(8)}:00:00Z`);
const canvas = id("mapa");
const ctx = canvas.getContext("2d");
let grilla;
let solicitud = 0;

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
  id("diagnostico").textContent = datos.tema === "helada"
    ? (datos.helada ? "El pronóstico baja de 0 °C." : "El pronóstico se mantiene en 0 °C o más.")
    : "";
  id("detalle").textContent = `${formato.format(fecha(datos.hora))} · celda ${datos.celda.join(", ")}`;
  id("tabla-unidad").textContent = datos.unidad;
  id("horas").replaceChildren(...datos.tiempos.map((hora, i) => {
    const fila = document.createElement("tr");
    fila.insertCell().textContent = formato.format(fecha(hora));
    fila.insertCell().textContent = numero.format(datos.serie[i]);
    return fila;
  }));
  id("estado").textContent = datos.origen === "caché sin actualizar"
    ? `Pronóstico guardado. Última descarga ${formato.format(datos.actualizado * 1000)}.`
    : `GFS descargado el ${formato.format(datos.actualizado * 1000)} (Lima).`;
  dibujar(datos);
}

async function consultar() {
  const actual = ++solicitud;
  id("estado").textContent = "Consultando el pronóstico…";
  id("resultado").hidden = true;
  id("formulario").setAttribute("aria-busy", "true");
  const q = new URLSearchParams({
    lat: id("latitud").value, lon: id("longitud").value, q: id("pregunta").value,
  });
  try {
    const respuesta = await fetch(`/api/pronostico?${q}`);
    const datos = await respuesta.json();
    if (actual !== solicitud) return;
    if (!respuesta.ok) throw new Error(datos.error);
    mostrar(datos);
  } catch (error) {
    if (actual === solicitud) id("estado").textContent = error instanceof TypeError
      ? "No se pudo conectar con el servidor. Intenta otra vez."
      : error.message;
  } finally {
    if (actual === solicitud) id("formulario").removeAttribute("aria-busy");
  }
}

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
