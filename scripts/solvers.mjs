// XPBD と NeDO を同じ実験で動かし、同じ時刻の高さ・位置・接触を並べて比べる
// 使い方: node scripts/solvers.mjs [モード,…|all] [秒] [画像の接頭辞]     (Q=low, A='{"preset":…}' で左右の材質を指定)
import { launch } from './browser.mjs';
const [,, ms = 'all', sec = '3', out] = process.argv, base = process.env.BASE ?? 'http://localhost:5199/', q = process.env.Q ?? 'low';
const all = ['floor', 'cloth', 'drop', 'collide', 'compress', 'net', 'vibrate', 'pull', 'hang', 'slope', 'rotate'], modes = ms === 'all' ? all : ms.split(',');
const b = await launch(), rows = [];
async function one(mode, solver) {
  const p = await b.newPage({ viewport: { width: 640, height: 480 } }), log = [];
  p.on('console', (m) => { if (/error|warning/.test(m.type())) log.push(m.text().slice(0, 200)); }); p.on('pageerror', (e) => log.push(e.message));
  await p.goto(`${base}?mode=${mode}&q=${q}&solver=${solver}`); await p.waitForFunction(() => window.__lab?.frames > 5, null, { timeout: 20000 });
  const r = await p.evaluate(async ([T, A]) => {
    const L = window.__lab; if (A) for (const [i, a] of A.entries()) L.panels[i].params && Object.assign(L.panels[i].params, a);
    if (A) L.reset(); const S = [], t0 = performance.now(); let next = 0;
    await new Promise((ok) => { const f = () => { const w = L.engine.world; if (w.t >= next) { next += T / 6; S.push([0, 1].map((id) => { const b = w.bodies[id], c = [0, 0, 0]; let lo = 9, hi = -9; for (let i = 0; i < b.count; i++) for (let k = 0; k < 3; k++) { const v = w.x[(b.offset + i) * 3 + k]; c[k] += v * b.topo.massFrac[i]; if (k === 1) { lo = Math.min(lo, v); hi = Math.max(hi, v); } } return [hi - lo, c[0], c[1]].map((v) => v.toFixed(2)).join('/'); })); } if (w.t >= T || performance.now() - t0 > 20000) ok(); else requestAnimationFrame(f); }; f(); });
    const w = L.engine.world, e = L.engine; let cl = [9, -9]; if (w.cloth && w.clothActive) for (let i = 0; i < w.cloth.count; i++) { const y = w.x[(w.clothOffset + i) * 3 + 1]; cl = [Math.min(cl[0], y), Math.max(cl[1], y)]; }
    return { S, t: w.t, ms: e.physMs, rec: e.recoveries, cl: w.clothActive ? cl.map((v) => v.toFixed(2)).join('~') : '', plate: w.frames.filter((f) => f.dyn >= 0).map((f) => f.pos[1].toFixed(2)).join(','), v: Math.sqrt(w.v.reduce((s, v) => s + v * v, 0) / w.n).toFixed(2), kind: e.kind };
  }, [Number(sec), process.env.A ? JSON.parse(process.env.A) : null]);
  if (out) await p.screenshot({ path: `${out}-${mode}-${solver}.png` }); await p.close();
  return `${mode.padEnd(8)} ${r.kind.padEnd(10)} A ${r.S.map((s) => s[0]).join('  ')}\n${' '.repeat(20)}B ${r.S.map((s) => s[1]).join('  ')}  布 ${r.cl} 板 ${r.plate} 速さ ${r.v} ${r.ms.toFixed(1)}ms 復旧 ${r.rec} ${log.join('|')}`;
}
const todo = modes.flatMap((m) => [[m, 'xpbd'], [m, 'nedo']]); let k = 0;
await Promise.all(Array.from({ length: Number(process.env.PAR ?? 3) }, async () => { while (k < todo.length) { const i = k++; rows[i] = await one(...todo[i]).catch((e) => `${todo[i]} 失敗 ${e.message.slice(0, 200)}`); } }));
console.log('高さ/x/y を等間隔に 6 回\n' + rows.join('\n')); await b.close();
