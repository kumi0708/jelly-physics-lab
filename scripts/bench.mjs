// 性能計測。垂直同期の上限を外し、1 条件ずつ単独で測る
// 使い方: node scripts/bench.mjs <エンジン> <品質,品質...> <モード,モード...> [幅x高さ]
import { launch } from './browser.mjs';
const [,, engine = 'cpu', qs = 'high', ms = 'floor,cloth', size = '1920x1080'] = process.argv, base = process.env.BASE ?? 'http://localhost:5199/', [width, height] = size.split('x').map(Number);
// VSYNC=1 で通常の 60Hz 表示と同じ条件にする
const b = await launch(process.env.VSYNC ? [] : ['--disable-gpu-vsync', '--disable-frame-rate-limit']);
for (const q of qs.split(',')) for (const mode of ms.split(',')) {
  const p = await b.newPage({ viewport: { width, height }, deviceScaleFactor: 1 }); await p.goto(`${base}?mode=${mode}&q=${q}&${engine === "nedo" ? "solver=nedo" : "engine=" + engine}`); await p.waitForFunction(() => window.__lab?.frames > 5);
  await p.waitForTimeout(2000); const r = await p.evaluate(async () => { const a = __lab.probe(), t = performance.now(); await new Promise((f) => setTimeout(f, 2500)); const z = __lab.probe(), d = (performance.now() - t) / 1000; return { fps: (z.frames - a.frames) / d, rate: (z.t - a.t) / d, ms: z.physMs, n: z.particles, c: z.constraints, en: z.engine, be: z.backend }; });
  console.log(`${q} | ${mode} | ${r.be} | ${r.en} | 粒子 ${r.n} | 拘束 ${r.c} | 物理 ${r.ms.toFixed(1)} ms | 描画 ${r.fps.toFixed(0)} FPS | 実時間比 ${(r.rate * 100).toFixed(0)}%`); await p.close();
}
await b.close();
