// Captura solo el lienzo del mapa del visor (temperatura mínima) para la escena del problema.
import puppeteer from "/Users/thealejo/.npm/_npx/702923228c2ce1e6/node_modules/puppeteer-core/lib/puppeteer/puppeteer-core.js";
const OUT = decodeURIComponent(new URL("./cordillera-pitch/assets/capturas/", import.meta.url).pathname);
const b = await puppeteer.launch({ executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", headless: "new", defaultViewport: { width: 1600, height: 1400, deviceScaleFactor: 3 } });
const p = await b.newPage();
await p.goto("http://127.0.0.1:8000", { waitUntil: "domcontentloaded" });
await p.waitForFunction(() => /actualizado/i.test(document.querySelector("#estado")?.innerText || ""), { timeout: 120000 });
await new Promise(r => setTimeout(r, 1500));
await p.evaluate(() => { document.querySelector("#marcador")?.setAttribute("hidden", ""); });
await (await p.$("#mapa")).screenshot({ path: OUT + "mapa-tmin.png" });
const box = await (await p.$("#mapa")).boundingBox(); console.log(JSON.stringify(box));
await b.close();
