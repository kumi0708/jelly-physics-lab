// CPU 版と GPU 版を同じ条件で動かし、性質 (体積・変形・重心) を並べて表示する
// 使い方: node scripts/compare.mjs <品質> <秒> <モード...>
import { launch } from './browser.mjs';
const [,, q = 'medium', sec = '4', ...modes] = process.argv, base = process.env.BASE ?? 'http://localhost:5199/';
const b = await launch();
const jobs = modes.flatMap((mode) => ['cpu', 'gpu'].map((engine) => ({ mode, engine })));
const one = async ({ mode, engine }) => {
  const p = await b.newPage({ viewport: { width: 1280, height: 760 } }), log = [];
  p.on('console', (m) => { if (['error', 'warning'].includes(m.type())) log.push(m.text().slice(0, 300)); }); p.on('pageerror', (e) => log.push(e.message));
  await p.goto(`${base}?mode=${mode}&q=${q}&engine=${engine}`); await p.waitForFunction(() => window.__lab?.frames > 5, null, { timeout: 15000 });
  await p.waitForFunction((t) => window.__lab.probe().t >= t, Number(sec), { timeout: 30000 }).catch(() => log.push('時間切れ'));
  const r = await p.evaluate(() => window.__lab.probe());
  const f = (v) => (typeof v === 'number' ? v.toFixed(3) : Array.isArray(v) || v?.length ? Array.from(v, (n) => n.toFixed(2)).join('/') : v);
  console.log(`${mode} ${engine} fps ${r.fps.toFixed(0)} phys ${r.physMs.toFixed(1)}ms t ${r.t.toFixed(2)} rec ${r.recoveries}`, r.metrics.map((m) => Object.entries(m).map(([k, v]) => `${k}=${f(v)}`).join(' ')).join('\n     | '), 'hits', r.hits.map((h) => Math.round(h)).join(','), log.slice(0, 2).join(' / '));
  await p.close();
};
// PAR=1 (既定) は速度計測用の単独実行。物性だけ比べるときは並列にしてよい
const par = Number(process.env.PAR ?? 1);
await Promise.all(Array.from({ length: par }, async () => { for (let j; (j = jobs.shift()); ) await one(j); }));
await b.close();
