// README と OGP に載せる画像とアニメ GIF を、実際に動くアプリから撮る
// 使い方: node scripts/media.mjs <名前...> (省略時はすべて)
import { mkdirSync, writeFileSync } from 'node:fs';
import gifenc from 'gifenc';
import { PNG } from 'pngjs';
import { launch } from './browser.mjs';
const { GIFEncoder, quantize, applyPalette } = gifenc, base = process.env.BASE ?? 'http://localhost:5199/', only = process.argv.slice(2);
mkdirSync('docs/images', { recursive: true }); mkdirSync('public', { recursive: true });
const b = await launch(), want = (n) => !only.length || only.includes(n);
const open = async (q, size, dpr = 1, touch = false) => { const c = await b.newContext({ viewport: { width: size[0], height: size[1] }, deviceScaleFactor: dpr, hasTouch: touch, isMobile: touch }), p = await c.newPage(); await p.goto(`${base}?${q}`); await p.waitForFunction(() => window.__lab?.frames > 5, null, { timeout: 20000 }); return p; };
const until = (p, t) => p.waitForFunction((x) => window.__lab.probe().t >= x, t, { timeout: 30000 });
const at = (p, i, dy = 0) => p.evaluate(([i, dy]) => { const l = window.__lab, w = l.engine.world, v = l.orbit.target.clone(); if (i < 2) v.set(...l.probe().metrics[i].com); else { const c = w.cloth, k = (w.clothOffset + Math.floor(c.nz * 0.5) * c.nx + Math.floor(c.nx * 0.5)) * 3; v.set(w.x[k], w.x[k + 1], w.x[k + 2]); } v.y += dy; v.project(l.stage.camera); return [(v.x * 0.5 + 0.5) * innerWidth, (-v.y * 0.5 + 0.5) * innerHeight]; }, [i, dy]);
const shots = {
  hero: async () => { const p = await open('mode=floor&q=high', [1600, 900]); await until(p, 1.5); const [x, y] = await at(p, 0, 0.15); await p.mouse.move(x, y); await p.mouse.down(); await p.mouse.move(x - 60, y - 110, { steps: 14 }); await until(p, 2.6); await p.screenshot({ path: 'docs/images/hero.jpg', type: 'jpeg', quality: 88 }); },
  cloth: async () => { const p = await open('mode=cloth&q=high', [1280, 760]); await until(p, 3); await p.screenshot({ path: 'docs/images/cloth.jpg', type: 'jpeg', quality: 86 }); },
  net: async () => { const p = await open('mode=net&q=high', [1280, 760]); await until(p, 2.5); await p.screenshot({ path: 'docs/images/net.jpg', type: 'jpeg', quality: 86 }); },
  compress: async () => { const p = await open('mode=compress&q=high', [1280, 760]); await until(p, 1.9); await p.screenshot({ path: 'docs/images/compress.jpg', type: 'jpeg', quality: 86 }); },
  internals: async () => { const p = await open('mode=floor&q=medium', [1280, 760]); await until(p, 1); await p.getByRole('button', { name: '技術可視化', exact: true }).click(); await p.getByRole('button', { name: '四面体', exact: true }).first().click(); await p.waitForTimeout(900); await p.screenshot({ path: 'docs/images/internals.jpg', type: 'jpeg', quality: 86 }); },
  mobile: async () => { const p = await open('mode=cloth', [390, 844], 2, true); await until(p, 2.6); await p.screenshot({ path: 'docs/images/mobile.jpg', type: 'jpeg', quality: 84 }); },
  og: async () => { const p = await open('mode=floor&q=high', [1200, 630]); await p.keyboard.press('h'); await p.addStyleTag({ content: '.showui,.toast{display:none!important}' }); await until(p, 2); await p.screenshot({ path: 'public/og.jpg', type: 'jpeg', quality: 88 }); },
};
/** 操作しながら連続撮影して GIF にする。コマ間はシミュレーション時間でそろえる */
const gif = (name, mode, start, n, act) => async () => {
  const W = 640, H = 380, p = await open(`mode=${mode}&q=medium`, [W * 2, H * 2]); await p.keyboard.press('h'); await p.addStyleTag({ content: '.showui,.toast{display:none!important}' }); await until(p, start);
  // 撮影が遅くても滑らかになるよう、物理を止めて 1 コマずつ送る
  await p.evaluate(() => { window.__lab.setPaused(true); }); const enc = GIFEncoder(), fr = []; let pal = null;
  for (let k = 0; k < n; k++) {
    await act?.(p, k); await p.evaluate(() => { const l = window.__lab, s = Math.round(1 / 60 / l.engine.world.h) * 2, t = l.engine.world.sub + s; l.engine.stepExact(s); window.__goal = t; }); await p.waitForFunction(() => window.__lab.engine.world.sub >= window.__goal);
    await p.waitForTimeout(40); const im = PNG.sync.read(await p.screenshot({ type: 'png' })), o = new Uint8ClampedArray(W * H * 4);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (let c = 0; c < 4; c++) { const i = (y * 2 * im.width + x * 2) * 4 + c, r = im.width * 4; o[(y * W + x) * 4 + c] = (im.data[i] + im.data[i + 4] + im.data[i + r] + im.data[i + r + 4]) / 4; }
    fr.push(o);
  }
  // 全コマから間引いた画素で共通パレットを作り、色のちらつきを防ぐ
  const s = new Uint8ClampedArray(Math.floor((W * H * fr.length) / 23) * 4); for (let i = 0, j = 0; j + 3 < s.length; i += 23, j += 4) { const f = fr[Math.floor(i / (W * H))], q = (i % (W * H)) * 4; if (!f) break; s.set(f.subarray(q, q + 4), j); }
  pal = quantize(s, 256); let last = null;
  for (const f of fr) { const ix = applyPalette(f, pal.slice(0, 255)), cur = ix.slice(); if (last) for (let i = 0; i < ix.length; i++) if (ix[i] === last[i]) ix[i] = 255; enc.writeFrame(ix, W, H, { palette: pal, delay: 30, transparent: !!last, transparentIndex: 255, dispose: 1 }); last = cur; }
  enc.finish(); writeFileSync(`docs/images/${name}.gif`, enc.bytes()); console.log(name, (enc.bytes().length / 1e6).toFixed(1) + ' MB');
};
let o = [0, 0];
const drag = (i, path, dy = 0) => async (p, k) => { if (k === 2) { o = await at(p, i, dy); await p.mouse.move(...o); await p.mouse.down(); } const g = path(k); if (k > 2 && g) await p.mouse.move(o[0] + g[0], o[1] + g[1]); if (k > 2 && !g) await p.mouse.up(); };
shots.grab = gif('grab', 'floor', 1.2, 78, drag(0, (k) => (k < 38 ? [-30 * Math.min(1, (k - 2) / 24), -170 * Math.min(1, (k - 2) / 24)] : null), 0.15));
shots.pullcloth = gif('cloth', 'cloth', 2.6, 84, drag(2, (k) => (k < 52 ? [150 * Math.sin(k / 9), -120 * Math.min(1, k / 21)] : null)));
shots.drop = gif('drop', 'drop', 0.02, 64);
await Promise.all(Object.entries(shots).filter(([n]) => want(n)).map(([n, f]) => f().catch((e) => console.log('失敗', n, e.message.split('\n')[0]))));
await b.close();
