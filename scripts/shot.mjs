// 使い方: node scripts/shot.mjs <出力接頭辞> "<クエリ>##<幅>x<高さ>##<秒>##<実行するJS>" ...
import { launch } from './browser.mjs';
const [,, out, ...jobs] = process.argv, base = process.env.BASE ?? 'http://localhost:5199/';
const b = await launch();
await Promise.all(jobs.map(async (j, i) => {
  const [q, size0, sec = '2.5', js = ''] = j.split('##'), size = size0 || '1440x860', [width, height] = size.split('x').map(Number);
  const p = await b.newPage({ viewport: { width, height }, deviceScaleFactor: 1, hasTouch: width < 820, isMobile: width < 820 });
  const log = []; p.on('console', (m) => { if (!/vite|DevTools/.test(m.text())) log.push(m.type() + ': ' + m.text().slice(0, 900)); }); p.on('pageerror', (e) => log.push('PAGEERR ' + e.message));
  await p.goto(base + '?' + q); await p.waitForFunction(() => window.__lab?.frames > 5, null, { timeout: 15000 }).catch(() => log.push('timeout'));
  if (js) await p.evaluate(js); await p.waitForTimeout(Number(sec) * 1000);
  const s = await p.evaluate(() => { const r = window.__lab?.probe(); return r && { fps: r.fps.toFixed(0), phys: r.physMs.toFixed(1), be: r.backend, en: r.engine, q: r.quality, sc: r.scale, t: r.t.toFixed(2), rec: r.recoveries, note: r.note }; });
  console.log(i, q, JSON.stringify(s), [...new Set(log)].slice(0, 5).join('\n')); await p.screenshot({ path: `${out}-${i}.png` });
}));
await b.close();
