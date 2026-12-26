// iOS と同じ WebKit で「初めて開いた端末」の起動を確かめる
// シェーダーは OS にキャッシュされるので、毎回少し違う定数を混ぜて初回と同じ条件にする
// 使い方: node scripts/webkit.mjs <画像の接頭辞> "<クエリ>" ...   (WARM=1 でキャッシュを許す)
import { existsSync, readdirSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { webkit } from 'playwright';
const root = join(homedir(), 'Library/Caches/ms-playwright'), dir = existsSync(webkit.executablePath()) ? null : readdirSync(root).filter((n) => /^webkit-\d+$/.test(n)).sort().pop();
const [,, out, ...qs] = process.argv, base = process.env.BASE ?? 'http://localhost:5199/', b = await webkit.launch(dir ? { executablePath: join(root, dir, 'pw_run.sh') } : {});
for (const [i, q] of qs.entries()) {
  const c = await b.newContext({ viewport: { width: 393, height: 760 }, deviceScaleFactor: 2, hasTouch: true, isMobile: true }), p = await c.newPage(), log = [];
  p.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') log.push(m.text().slice(0, 300)); }); p.on('pageerror', (e) => log.push('ERR ' + e.message.slice(0, 300)));
  await p.addInitScript((warm) => {
    window.G = { gap: 0, shown: 0, links: [] }; let last = 0; const f = (t) => { if (last) G.gap = Math.max(G.gap, t - last); last = t; if (!G.shown && window.__lab && !document.getElementById('boot')) G.shown = Math.round(t); requestAnimationFrame(f); }; requestAnimationFrame(f);
    if (warm) return; const k = (Math.random() * 1e-9).toFixed(20);
    const W = WebGL2RenderingContext.prototype, ss = W.shaderSource; W.shaderSource = function (s, t) { ss.call(this, s, t.replace(/fragColor = ([^;]+);(?![\s\S]*fragColor = )/, `fragColor = $1; fragColor.x += ${k};`)); };
    if (window.GPUDevice) { const D = GPUDevice.prototype, cs = D.createShaderModule; D.createShaderModule = function (d) { return cs.call(this, { ...d, code: d.code.replace(/(@fragment[\s\S]*)(\n\s*return output;)/, `$1\noutput.color.x += ${k};$2`) }); }; }
    const gp = W.getProgramParameter; W.getProgramParameter = function (a, e) { const t = performance.now(), r = gp.call(this, a, e); if (performance.now() - t > 5) G.links.push(Math.round(performance.now() - t)); return r; };
  }, !!process.env.WARM);
  const t0 = Date.now(); await p.goto(base + '?' + q); await p.waitForFunction(() => window.__lab?.probe().t > 0.5, null, { timeout: 45000 }).catch(() => log.push('時間切れ'));
  const r = await p.evaluate(() => ({ g: G, r: window.__lab?.probe(), boot: document.getElementById('boot')?.innerText }));
  console.log(`${q || '(既定)'}: ${r.r?.backend} 動き出すまで ${((Date.now() - t0) / 1000).toFixed(1)}s / 起動画面が消えた ${(r.g.shown / 1000).toFixed(1)}s / 最長の停止 ${(r.g.gap / 1000).toFixed(1)}s / 同期リンク ${r.g.links.length}件`, r.g.links.sort((x, y) => y - x).slice(0, 12).join(','), r.boot ?? '', [...new Set(log)].slice(0, 3).join(' | '));
  await p.screenshot({ path: `${out}-${i}.png` }); await c.close();
}
await b.close();
