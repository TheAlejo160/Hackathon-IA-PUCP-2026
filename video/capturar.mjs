// Capturas reales del visor Cordillera (servidor local con --modelo v26h) para el video pitch.
import puppeteer from "/Users/thealejo/.npm/_npx/702923228c2ce1e6/node_modules/puppeteer-core/lib/puppeteer/puppeteer-core.js";
const OUT = decodeURIComponent(new URL("./pitch/assets/capturas/", import.meta.url).pathname);
const espera = ms => new Promise(r => setTimeout(r, ms));
const browser = await puppeteer.launch({
  executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless: "new", defaultViewport: { width: 1920, height: 1080, deviceScaleFactor: 1.5 },
});
const page = await browser.newPage();
await page.emulateMediaFeatures([{ name: "prefers-reduced-motion", value: "reduce" }]);
await page.goto("http://127.0.0.1:8000", { waitUntil: "domcontentloaded", timeout: 120000 });
await page.waitForFunction(() => /actualizado/i.test(document.querySelector("#estado")?.innerText || ""), { timeout: 120000 });
await espera(1500);
const shot = async (n, sel) => {
  if (sel) await page.$eval(sel, e => e.scrollIntoView({ block: "center" }));
  await espera(700); await page.screenshot({ path: OUT + n + ".png" }); console.log(n);
};
const preguntar = async texto => {
  const antes = await page.$eval("#resultado", e => e.innerText);
  await page.$eval("#pregunta", e => { e.value = ""; });
  await page.type("#pregunta", texto, { delay: 10 });
  await page.click("#consultar");
  await page.waitForFunction(a => document.querySelector("#resultado").innerText !== a, { timeout: 60000 }, antes);
  await espera(1000);
};
await page.evaluate(() => window.scrollTo(0, 0));
await shot("01-inicio");
const box = await (await page.$("#mapa")).boundingBox();
await page.mouse.click(box.x + box.width * 0.62, box.y + box.height * 0.40);
await shot("02-celda", "#mapa");
await preguntar("¿Habrá helada mañana de madrugada?");
await shot("03-helada", "#resultado");
await shot("04-tabla", "#detalle");
await preguntar("¿Cuál será el viento mínimo mañana?");
await shot("05-viento-min", "#resultado");
await preguntar("¿Cuál será el viento máximo mañana?");
await shot("06-viento-max", "#resultado");
await preguntar("¿y el promedio?");
await shot("07-promedio", "#resultado");
await shot("08-promedio-tabla", "#detalle");
await page.click("#prioridad-titulo").catch(() => {});
await preguntar("¿Qué parcelas priorizo por helada?");
await shot("09-prioridad", "#prioridad");
await page.select("#capa", "humedad"); await page.select("#medida", "max");
await shot("10-humedad", "#mapa");
await page.select("#capa", "viento");
await shot("11-viento-mapa", "#mapa");
await browser.close();
