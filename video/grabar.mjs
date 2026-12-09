// Graba tomas reales del visor Cordillera (servidor local, --modelo v26h) con cursor visible y ritmo humano.
// Uso: node grabar.mjs [toma...]   Tomas: celda helada viento prioridad capas
import puppeteer from "/Users/thealejo/.npm/_npx/702923228c2ce1e6/node_modules/puppeteer-core/lib/puppeteer/puppeteer-core.js";
const OUT = decodeURIComponent(new URL("./pitch/assets/demo/", import.meta.url).pathname);
const espera = ms => new Promise(r => setTimeout(r, ms));
const CURSOR = `(() => { if (document.getElementById('cursor-demo')) return;
  const c = document.createElement('div'); c.id = 'cursor-demo';
  c.innerHTML = '<svg width="28" height="28" viewBox="0 0 24 24"><path d="M3 2l7 19 2.5-7.5L20 11z" fill="#111" stroke="#fff" stroke-width="1.6" stroke-linejoin="round"/></svg>';
  Object.assign(c.style, {position:'fixed', left:'0', top:'0', zIndex: 2147483647, pointerEvents:'none', transform:'translate(-100px,-100px)'});
  const anillo = document.createElement('div'); Object.assign(anillo.style, {position:'fixed', width:'36px', height:'36px', borderRadius:'50%', border:'3px solid #1f6f4a', zIndex:2147483646, pointerEvents:'none', opacity:'0'});
  document.documentElement.append(c, anillo);
  addEventListener('mousemove', e => { c.style.transform = 'translate(' + (e.clientX - 3) + 'px,' + (e.clientY - 2) + 'px)'; }, true);
  addEventListener('mousedown', e => { anillo.style.left = (e.clientX - 18) + 'px'; anillo.style.top = (e.clientY - 18) + 'px';
    anillo.animate([{opacity: .9, transform: 'scale(.4)'}, {opacity: 0, transform: 'scale(1.4)'}], {duration: 450, easing: 'ease-out'}); }, true);
})()`;
let x = 960, y = 540;
async function mover(page, tx, ty, ms = 700) {
  const pasos = Math.max(12, Math.round(ms / 16)), x0 = x, y0 = y;
  for (let i = 1; i <= pasos; i++) { const t = i / pasos, e = t < .5 ? 2*t*t : 1 - (-2*t + 2) ** 2 / 2;
    await page.mouse.move(x0 + (tx - x0) * e, y0 + (ty - y0) * e); await espera(16); }
  x = tx; y = ty;
}
async function centro(page, sel) { const b = await (await page.$(sel)).boundingBox(); return [b.x + b.width / 2, b.y + b.height / 2]; }
async function clic(page, sel) { const [cx, cy] = await centro(page, sel); await mover(page, cx, cy); await espera(150); await page.mouse.down(); await espera(90); await page.mouse.up(); await espera(250); }
async function desplazar(page, dy, ms = 900) { const pasos = Math.round(ms / 16); for (let i = 0; i < pasos; i++) { await page.mouse.wheel({ deltaY: dy / pasos }); await espera(16); } await espera(300); }
async function escribir(page, texto) { await page.$eval('#pregunta', e => { e.value = ''; }); await clic(page, '#pregunta');
  for (const ch of texto) { await page.keyboard.type(ch); await espera(45 + (ch === ' ' ? 40 : 0)); } await espera(350); }
async function preguntar(page, texto) { const antes = await page.$eval('#resultado', e => e.innerText); await escribir(page, texto); await clic(page, '#consultar');
  await page.waitForFunction(a => document.querySelector('#resultado').innerText !== a, { timeout: 60000 }, antes); await espera(1400); }
async function boton(page, texto) { const h = await page.evaluateHandle(t => [...document.querySelectorAll('button')].find(b => b.innerText.trim() === t), texto);
  const b = await h.asElement().boundingBox(); await mover(page, b.x + b.width / 2, b.y + b.height / 2); await espera(150); await page.mouse.down(); await espera(90); await page.mouse.up(); }
async function irA(page, sel, bloque = 'start', margen = 90) { const top = await page.$eval(sel, (e, m) => e.getBoundingClientRect().top + scrollY - m, margen); const dy = top - await page.evaluate(() => scrollY); await desplazar(page, dy); }

const TOMAS = {
  async celda(page) { await espera(1200); const m = await (await page.$('#mapa')).boundingBox();
    await desplazar(page, 330, 1400); const m2 = await (await page.$('#mapa')).boundingBox();
    await mover(page, m2.x + m2.width * .3, m2.y + m2.height * .3, 1100); await espera(500);
    await mover(page, m2.x + m2.width * .62, m2.y + m2.height * .40, 1200); await espera(200);
    await page.mouse.down(); await espera(90); await page.mouse.up(); await espera(1800); },
  async helada(page) { await TOMAS._prep(page); await preguntar(page, '¿Habrá helada mañana de madrugada?'); await espera(1500);
    await irA(page, '#detalle'); await espera(1200); await desplazar(page, 420, 2200); await espera(1500); },
  async viento(page) { await TOMAS._prep(page); await preguntar(page, '¿Cuál será el viento mínimo mañana?'); await espera(1600);
    await preguntar(page, '¿Cuál será el viento máximo mañana?'); await espera(1600);
    await preguntar(page, '¿y el promedio?'); await espera(1500); await irA(page, '#detalle'); await desplazar(page, 380, 2000); await espera(1500); },
  async prioridad(page) { await TOMAS._prep(page); await boton(page, 'Priorizar heladas');
    await espera(800); const antes = ''; await page.waitForFunction(() => !document.querySelector('#prioridad').hidden, { timeout: 60000 }).catch(() => {});
    await espera(1500); await irA(page, '#prioridad'); await espera(3000); },
  async capas(page) { await espera(800); await desplazar(page, 330, 1200);
    for (const [capa, medida] of [['humedad', 'max'], ['viento', 'max'], ['temperatura', 'min']]) {
      await clic(page, '#capa'); await page.select('#capa', capa); await espera(1300); await clic(page, '#medida'); await page.select('#medida', medida); await espera(2000); } },
  async _prep(page) { await desplazar(page, 330, 900); const m = await (await page.$('#mapa')).boundingBox();
    await mover(page, m.x + m.width * .62, m.y + m.height * .40, 600); await page.mouse.down(); await page.mouse.up(); await espera(1200);
    await irA(page, '#consulta-titulo', 'start', 40); await espera(400); },
};

const browser = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: 'new', defaultViewport: { width: 1920, height: 1080, deviceScaleFactor: 1 } });
for (const nombre of (process.argv.slice(2).length ? process.argv.slice(2) : ['celda', 'helada', 'viento', 'prioridad', 'capas'])) {
  const page = await browser.newPage(); x = 960; y = 540;
  await page.goto('http://127.0.0.1:8000', { waitUntil: 'domcontentloaded', timeout: 120000 });
  await page.waitForFunction(() => /actualizado/i.test(document.querySelector('#estado')?.innerText || ''), { timeout: 120000 });
  await page.evaluate(() => { document.body.style.zoom = '1.4'; }); await page.evaluate(CURSOR); await page.mouse.move(x, y); await espera(800);
  const rec = await page.screencast({ path: OUT + nombre + '.webm' });
  await TOMAS[nombre](page); await espera(500); await rec.stop(); await page.close(); console.log('grabado', nombre);
}
await browser.close();
