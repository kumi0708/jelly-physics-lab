// 実ブラウザでの動作検証。node scripts/e2e.mjs [名前の一部...]
// BASE で対象 URL、PAR で同時に開くページ数、OUT で失敗時の画像の保存先を変えられる
import { mkdirSync } from 'node:fs';
import { launch } from './browser.mjs';
const base = process.env.BASE ?? 'http://localhost:5199/', only = process.argv.slice(2), OUT = process.env.OUT ?? 'node_modules/.e2e';
mkdirSync(OUT, { recursive: true });

const MODES = ['floor', 'cloth', 'drop', 'collide', 'compress', 'net', 'vibrate', 'pull', 'hang', 'slope', 'rotate'];
const ok = (c, m) => { if (!c) throw new Error(m); };
const cases = [], test = (name, fn, o = {}) => cases.push({ name, fn, ...o });

/** ページ操作のまとめ */
class P {
  constructor(page, log) { this.page = page; this.log = log; }
  async open(q) { await this.page.goto(`${base}?${q}`); await this.page.waitForFunction(() => window.__lab?.frames > 5, null, { timeout: 20000 }); }
  probe() { return this.page.evaluate(() => window.__lab.probe()); }
  /** シミュレーション時間を s 秒待つ (壁時計ではなく物理の時刻で待つので、負荷に左右されにくい) */
  async sim(s) { const t = (await this.probe()).t; await this.page.waitForFunction((x) => window.__lab.probe().t >= x, t + s, { timeout: 30000 }); }
  com(b) { return this.page.evaluate((i) => Array.from(window.__lab.probe().metrics[i].com), b); }
  /** ゼリーの重心、または布の中央粒子の画面座標 */
  at(b) { return this.page.evaluate((i) => {
    const l = window.__lab, w = l.engine.world, v = l.orbit.target.clone();
    if (i < 2) v.set(...l.probe().metrics[i].com); else { const c = w.cloth, k = (w.clothOffset + Math.floor(c.nz / 2) * c.nx + Math.floor(c.nx / 2)) * 3; v.set(w.x[k], w.x[k + 1], w.x[k + 2]); }
    v.project(l.stage.camera); return [(v.x * 0.5 + 0.5) * innerWidth, (-v.y * 0.5 + 0.5) * innerHeight];
  }, b); }
  async grab(b, dx, dy, hold = 0.5) { const [x, y] = await this.at(b); await this.page.mouse.move(x, y); await this.page.mouse.down(); await this.page.mouse.move(x + dx, y + dy, { steps: 12 }); await this.sim(hold); }
  finite() { return this.page.evaluate(() => { const w = window.__lab.engine.world; return w.x.every(Number.isFinite) && w.v.every(Number.isFinite); }); }
  click(label) { return this.page.getByRole('button', { name: label, exact: true }).click(); }
  /** UI のスライダーを実際に動かしたのと同じイベントを出す */
  slide(scope, label, v) { return this.page.evaluate(([s, l, x]) => { const e = document.querySelector(`${s} input[aria-label="${l}"]`); if (!e) throw new Error('スライダーが無い: ' + l); e.value = x; e.dispatchEvent(new Event('input', { bubbles: true })); }, [scope, label, v]); }
}
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

for (const sv of ['xpbd', 'nedo']) for (const m of MODES) test(`${sv === 'nedo' ? 'nedo ' : ''}モード ${m}: 起動して安定して動く`, async (p) => {
  await p.open('mode=floor&q=low&solver=' + sv); await p.page.click(`button[data-mode="${m}"]`); await p.sim(m === 'pull' ? 3.6 : 2.4);
  const r = await p.probe(); ok(r.mode === m, 'モードが切り替わらない'); ok((r.engine === 'nedo') === (sv === 'nedo'), 'ソルバーが違う: ' + r.engine); ok(await p.finite(), 'NaN'); ok(r.recoveries === 0, '復旧が発生');
  r.metrics.forEach((k, i) => ok(k.volume > 85 && k.volume < 115, `体積維持率 ${i}: ${k.volume}`));
});

for (const en of ['cpu', 'gpu', 'nedo']) {
  const eq = en === 'nedo' ? 'solver=nedo' : 'engine=' + en, kind = en === 'cpu' ? 'cpu-worker' : en;
  test(`${en}: 片方だけつかめる / もう片方は動かない`, async (p) => {
    await p.open(`mode=floor&q=low&${eq}`); await p.sim(1.2); const e = (await p.probe()).engine; ok(e === kind, '計算装置が違う: ' + e);
    const a = await p.com(0), b = await p.com(1); await p.grab(0, -40, -120);
    const a1 = await p.com(0), b1 = await p.com(1); ok(a1[1] > a[1] + 0.12, `左が持ち上がらない ${a1[1] - a[1]}`); ok(dist(b, b1) < 0.02, '右まで動いた');
    await p.page.mouse.up(); await p.sim(1.6); ok((await p.com(0))[1] < a[1] + 0.12, '離しても落ちない'); ok(await p.finite(), 'NaN');
  });
  test(`${en}: 同時につかむ`, async (p) => {
    await p.open(`mode=floor&q=low&${eq}`); await p.sim(1); await p.click('同時につかむ');
    const a = await p.com(0), b = await p.com(1); await p.grab(0, 0, -120); const a1 = await p.com(0), b1 = await p.com(1);
    ok(a1[1] > a[1] + 0.1 && b1[1] > b[1] + 0.1, `片方しか上がらない ${a1[1] - a[1]} ${b1[1] - b[1]}`); await p.page.mouse.up();
  });
  test(`${en}: クリックで押し込める`, async (p) => {
    await p.open(`mode=floor&q=low&${eq}`); await p.sim(1.6); const [x, y] = await p.at(1);
    await p.page.evaluate(() => { window.__pk = [0, 0]; const id = setInterval(() => window.__lab.probe().metrics.forEach((m, i) => { window.__pk[i] = Math.max(window.__pk[i], m.speed); }), 8); setTimeout(() => clearInterval(id), 3000); });
    await p.page.mouse.click(x, y); await p.sim(0.7); const k = await p.page.evaluate(() => window.__pk); ok(k[1] > 0.05, `右が反応しない ${k}`); ok(k[0] < k[1] * 0.5, `左まで反応 ${k}`);
  });
  test(`${en}: 布の取り付け・引っ張り・取り外し`, async (p) => {
    await p.open(`mode=cloth&q=low&${eq}`); await p.sim(2.5); const a = await p.com(0), b = await p.com(1);
    const top = () => p.page.evaluate(() => { const w = window.__lab.engine.world, c = w.cloth; let m = -9; for (let i = 0; i < c.count; i++) m = Math.max(m, w.x[(w.clothOffset + i) * 3 + 1]); return m; });
    const t0 = await top(); ok(t0 > 0.4 && t0 < 1.2, `布がゼリーに載っていない ${t0}`);
    await p.grab(2, 160, -40, 0.7); const moved = Math.max(dist(a, await p.com(0)), dist(b, await p.com(1))); ok(moved > 0.01, `布を引いてもゼリーが動かない ${moved}`);
    await p.page.mouse.up(); await p.click('布'); await p.sim(2.4); /* 持ち上げに 1.7 秒 + GPU 読み戻しの遅れ */ ok(!(await p.probe()).cloth, '布が外れない');
    await p.click('布'); await p.sim(1.5); ok((await p.probe()).cloth, '布が戻らない'); ok(await p.finite(), 'NaN');
  });
  test(`${en}: 極端な値でも発散しない`, async (p) => {
    await p.open(`mode=collide&q=low&${eq}`);
    const lab = { 硬さ: [0, 100], 弾性: [100, 0], 粘性: [0, 100], 質量: [0.3, 3], サイズ: [0.7, 1.3], 減衰率: [0, 100], 摩擦係数: [0, 1.5], 反発係数: [1, 0], 塑性変形率: [0, 100] };
    for (const [k, v] of Object.entries(lab)) { await p.slide('.ja', k, v[0]); await p.slide('.jb', k, v[1]); }
    await p.slide('.common', '重力', 100); await p.sim(1); for (const m of ['cloth', 'compress', 'net']) { await p.page.click(`button[data-mode="${m}"]`); await p.sim(1); }
    ok(await p.finite(), 'NaN'); const r = await p.probe(); ok(r.recoveries === 0, `復旧 ${r.recoveries} 回`);
  });
}

test('左右のパラメータが独立・同期・コピー・入れ替え', async (p) => {
  await p.open('mode=floor&q=low'); const J = () => p.page.evaluate(() => window.__lab.jelly.map((j) => ({ ...j })));
  const j0 = await J(); await p.slide('.ja', '硬さ', 90); let j = await J(); ok(j[0].hardness === 90 && j[1].hardness === j0[1].hardness, '左だけ変わるはず');
  await p.click('設定を同期'); await p.slide('.jb', '粘性', 77); j = await J(); ok(j[0].viscosity === 77 && j[1].viscosity === 77, '同期されない'); ok(j[0].color !== j[1].color, '色まで同じになった');
  await p.click('設定を同期'); await p.slide('.jb', '硬さ', 5); await p.click('左右を入れ替え'); j = await J(); ok(j[0].hardness === 5 && j[1].hardness === 90, '入れ替わらない');
  await p.click('右へコピー →'); j = await J(); ok(j[1].hardness === 5, 'コピーされない');
});
test('布の色を選べる / モードや品質を変えても残る', async (p) => {
  await p.open('mode=cloth&q=low'); await p.sim(1.5); const g = p.page.locator('.dock [aria-label="布の色"]'), hex = () => p.page.evaluate(() => '#' + window.__lab.stage.cloth.tone.base.value.getHexString());
  // 布が映っている画面中央の平均色
  const mean = async () => { const b = (await p.page.screenshot({ clip: { x: 560, y: 330, width: 160, height: 60 } })).toString('base64'); return p.page.evaluate(async (d) => { const i = new Image(); i.src = 'data:image/png;base64,' + d; await i.decode(); const c = document.createElement('canvas'); c.width = c.height = 1; const x = c.getContext('2d'); x.drawImage(i, 0, 0, 1, 1); return Array.from(x.getImageData(0, 0, 1, 1).data); }, b); };
  const a = await mean(); await g.locator('[data-c="#4f8fd0"]').click(); await p.page.waitForTimeout(300); const b = await mean(); ok(await hex() === '#4f8fd0' && b[2] - b[0] > a[2] - a[0] + 40, `青くならない ${a} → ${b}`);
  await g.locator('input[type=color]').fill('#aa33cc'); ok(await hex() === '#aa33cc', '自由な色が反映されない');
  await p.page.click('button[data-mode="net"]'); await p.sim(0.5); ok(await hex() === '#aa33cc', 'モードを変えると戻った'); await p.page.evaluate(() => window.__lab.setQuality('medium')); await p.sim(0.5); ok(await hex() === '#aa33cc', '品質を変えると戻った');
  ok(await p.page.locator('.dock [aria-label="布の色"] input').inputValue() === '#aa33cc', '選択欄の表示が違う');
});
test('材質プリセット 9 種', async (p) => {
  await p.open('mode=drop&q=low'); const s = p.page.getByLabel('左の材質'), v = await s.locator('option').evaluateAll((o) => o.map((e) => e.value).filter((x) => x !== 'custom')); ok(v.length === 9, `プリセットが ${v.length} 種`);
  for (const k of v) { await s.selectOption(k); await p.sim(0.25); } ok(await p.finite(), 'NaN');
});
test('一時停止・コマ送り・スロー・リセット', async (p) => {
  await p.open('mode=hang&q=low'); await p.sim(0.5); await p.click('一時停止'); await p.page.waitForTimeout(200); const t0 = (await p.probe()).sub; await p.page.waitForTimeout(300); ok((await p.probe()).sub === t0, '止まらない');
  await p.click('コマ送り (.)'); await p.page.waitForTimeout(250); const d = (await p.probe()).sub - t0; ok(d === 7, `1 コマで ${d} サブステップ`);
  await p.click('再生'); await p.click('スロー'); const t1 = (await p.probe()).t; await p.page.waitForTimeout(800); const r = ((await p.probe()).t - t1) / 0.8; ok(r > 0.03 && r < 0.25, `スロー倍率 ${r}`);
  await p.click('実験をリセット (R)'); await p.page.waitForTimeout(60); ok((await p.probe()).t < 0.2, 'リセットされない');
});
test('視点操作・UI 非表示・キーボード', async (p) => {
  await p.open('mode=floor&q=low'); await p.sim(0.3); const cam = () => p.page.evaluate(() => window.__lab.stage.camera.position.toArray()); const c0 = await cam();
  await p.page.mouse.move(720, 180); await p.page.mouse.down({ button: 'right' }); await p.page.mouse.move(860, 220, { steps: 6 }); await p.page.mouse.up({ button: 'right' }); await p.page.waitForTimeout(500); const c1 = await cam(); ok(dist(c0, c1) > 0.3, '回転しない');
  await p.page.mouse.wheel(0, 400); await p.page.waitForTimeout(500); ok(dist(c1, await cam()) > 0.1, 'ズームしない');
  await p.click('視点をリセット (C)'); await p.page.waitForTimeout(1200); ok(dist(c0, await cam()) < 0.1, '視点が戻らない');
  await p.page.keyboard.press('h'); ok(!(await p.page.locator('.dock').isVisible()), 'UI が消えない'); await p.page.keyboard.press('h'); ok(await p.page.locator('.dock').isVisible(), 'UI が戻らない');
});
test('技術可視化の全レイヤー', async (p) => {
  await p.open('mode=cloth&q=low'); await p.sim(1.5); await p.click('技術可視化'); const b = p.page.locator('.labview .layers button'), n = await b.count(); ok(n >= 12, `レイヤー ${n}`);
  for (let i = 0; i < n; i++) await b.nth(i).click(); await p.sim(0.5); for (let i = 0; i < n; i++) await b.nth(i).click(); ok(await p.finite(), 'NaN');
});
test('録画ファイルを保存できる', async (p) => {
  await p.open('mode=floor&q=low'); const d = p.page.waitForEvent('download', { timeout: 15000 }); d.catch(() => {}); /* 先に別の失敗が起きても、全体を落とさない */ await p.click('録画'); await p.page.waitForTimeout(900); await p.click('録画'); ok(/\.(mp4|webm)$/.test((await d).suggestedFilename()), 'ファイル名');
});
test('スマホ: 1 本指でつかむ・タップで押す・2 本指で視点', async (p) => {
  await p.open('mode=floor'); await p.sim(1.2); const c = await p.page.context().newCDPSession(p.page), T = (type, pts) => c.send('Input.dispatchTouchEvent', { type, touchPoints: pts.map(([x, y], id) => ({ x, y, id })) });
  ok((await p.page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)), '横スクロールが出る');
  const a = await p.com(0), [x, y] = await p.at(0); await T('touchStart', [[x, y]]); for (let i = 1; i <= 8; i++) await T('touchMove', [[x, y - i * 9]]); await p.sim(0.5); const up = (await p.com(0))[1] - a[1]; await T('touchEnd', []); ok(up > 0.08, `持ち上がらない ${up}`);
  await p.sim(0.8); const d = () => p.page.evaluate(() => window.__lab.stage.camera.position.distanceTo(window.__lab.orbit.target)); const d0 = await d();
  await T('touchStart', [[120, 190], [200, 190]]); for (let i = 1; i <= 8; i++) await T('touchMove', [[120 - i * 6, 190], [200 + i * 6, 190]]); await T('touchEnd', []); await p.page.waitForTimeout(500); ok((await d()) < d0 * 0.9, 'ピンチで寄らない');
  await p.page.locator('button[data-tab="a"]').tap(); ok(await p.page.locator('.jelly.ja').isVisible(), '左パネルが開かない'); await p.page.locator('button[data-tab="a"]').tap(); ok(!(await p.page.locator('.jelly.ja').isVisible()), '左パネルが閉じない');
}, { mobile: true });
test('WebGPU なし: WebGL 2 + CPU 物理で動き、GPU 物理と表示しない', async (p) => {
  await p.page.addInitScript(() => Object.defineProperty(Navigator.prototype, 'gpu', { get: () => undefined })); await p.open('mode=cloth&q=low&engine=gpu'); await p.sim(1.5);
  const r = await p.probe(); ok(r.backend === 'WebGL 2' && r.engine === 'cpu-worker', `${r.backend} ${r.engine}`); ok(await p.finite(), 'NaN'); const s = await p.page.locator('.status').innerText(); ok(/CPU物理/.test(s) && !/GPU物理/.test(s), s);
});
test('WebGPU で何も描けない端末では WebGL 2 で開き直す', async (p) => {
  // 送信を捨てて「初期化は成功するが画面は真っ白」の状態を作る
  await p.page.addInitScript(() => { if (!new URLSearchParams(location.search).has('webgl')) GPUQueue.prototype.submit = () => {}; });
  await p.page.goto(`${base}?mode=cloth&q=low`); await p.page.waitForURL(/webgl=auto/, { timeout: 15000 }); await p.page.waitForFunction(() => window.__lab?.frames > 5, null, { timeout: 20000 });
  const r = await p.probe(); ok(r.backend === 'WebGL 2' && r.mode === 'cloth', `${r.backend} ${r.mode}`);
}, { allow: /WebGL 2 で開き直します/ });
test('起動画面は最初の絵が出るまで消えない', async (p) => {
  await p.page.addInitScript(() => { new MutationObserver(() => { if (window.__gone === undefined && document.body && !document.getElementById('boot') && document.getElementById('view')) window.__gone = window.__frames ?? 0; }).observe(document, { childList: true, subtree: true }); const c = GPUQueue.prototype.submit; GPUQueue.prototype.submit = function (a) { window.__frames = (window.__frames ?? 0) + 1; return c.call(this, a); }; });
  await p.open('mode=floor&q=low'); const g = await p.page.evaluate(() => window.__gone); ok(g > 0, `描画前に消えた ${g}`);
});
test('計算装置を実行中に切り替えられる', async (p) => {
  await p.open('mode=cloth&q=low'); await p.sim(0.5); await p.click('共通設定'); const g = p.page.locator('[aria-label="XPBD の計算装置"]');
  for (const [k, e] of [['gpu', 'gpu'], ['cpu', 'cpu-worker'], ['gpu', 'gpu']]) { await g.locator(`[data-v=${k}]`).click(); await p.page.waitForFunction((x) => window.__lab.probe().engine === x, e, { timeout: 5000 }); await p.sim(0.6); ok(await p.finite(), 'NaN'); }
});
test('XPBD と NeDO を画面のトグルで切り替えられる', async (p) => {
  await p.open('mode=cloth&q=low'); await p.sim(0.5); await p.click('共通設定'); const g = p.page.locator('[aria-label="物理の解き方"]');
  for (const [k, e, label] of [['nedo', 'nedo', /NeDO/], ['xpbd', 'cpu-worker', /CPU物理/], ['nedo', 'nedo', /NeDO/]]) {
    await g.locator(`[data-v=${k}]`).click(); await p.page.waitForFunction((x) => window.__lab.probe().engine === x, e, { timeout: 15000 }); await p.sim(0.8); ok(await p.finite(), 'NaN');
    const t = await p.page.locator('.status').innerText(); ok(label.test(t), '表示が違う: ' + t);
  }
  // 準備が終わる前に続けて押しても、最後に選んだ方で動く
  await g.locator('[data-v=xpbd]').click(); await g.locator('[data-v=nedo]').click(); await g.locator('[data-v=xpbd]').click(); await p.page.waitForFunction(() => window.__lab.probe().engine === 'cpu-worker', null, { timeout: 15000 }); await p.sim(0.5); ok((await p.probe()).engine === 'cpu-worker' && await p.finite(), '続けて押すと食い違う');
});
test('NeDO: 品質 Auto では low で動き、XPBD に戻すと元の品質に戻る', async (p) => {
  await p.open('mode=floor&q=auto&solver=nedo'); await p.sim(0.5); ok((await p.probe()).quality === 'low', 'low で始まらない'); await p.click('共通設定'); const g = p.page.locator('[aria-label="物理の解き方"]');
  const q = []; for (const [k, e] of [['xpbd', 'cpu-worker'], ['nedo', 'nedo']]) { await g.locator(`[data-v=${k}]`).click(); await p.page.waitForFunction((x) => window.__lab.probe().engine === x, e, { timeout: 15000 }); q.push((await p.probe()).quality); await p.sim(0.4); }
  ok(q[0] === 'high' && q[1] === 'low', '品質 ' + q);
});
test('NeDO: WebGPU なしでは XPBD のまま動き、理由を表示する', async (p) => {
  await p.page.addInitScript(() => Object.defineProperty(Navigator.prototype, 'gpu', { get: () => undefined })); await p.open('mode=floor&q=low'); await p.click('共通設定');
  const g = p.page.locator('[aria-label="物理の解き方"]'); await g.locator('[data-v=nedo]').click(); await p.page.getByText('NeDO には WebGPU が必要です').waitFor({ timeout: 5000 }); await p.sim(0.5);
  const r = await p.probe(), t = await p.page.locator('.status').innerText(); ok(r.engine === 'cpu-worker' && !/NeDO/.test(t), `${r.engine} ${t}`); ok(await g.locator('[data-v=xpbd]').getAttribute('aria-pressed') !== 'false', 'トグルが XPBD に戻らない');
});
test('NeDO: 重みを取得できないときは XPBD で動き続ける', async (p) => {
  await p.page.route('**/nedo/weights.bin', (r) => r.abort()); await p.open('mode=floor&q=low&solver=nedo'); await p.sim(0.5);
  const r = await p.probe(), t = await p.page.locator('.status').innerText(); ok(r.engine === 'cpu-worker' && !/NeDO/.test(t), `${r.engine} ${t}`);
}, { allow: /NeDO を開始できない|ERR_FAILED/ });
test('モード・品質を切り替え続けてもメモリが増え続けない', async (p) => {
  await p.open('mode=floor&q=low'); const c = await p.page.context().newCDPSession(p.page);
  const round = async (k) => { for (const m of MODES) { await p.page.evaluate((x) => window.__lab.setMode(x), m); await p.page.waitForTimeout(90); } await p.page.evaluate((q) => window.__lab.setQuality(q), k % 2 ? 'medium' : 'low'); await p.page.waitForTimeout(150); };
  const read = async () => { await p.page.evaluate(() => { window.__lab.setQuality('low'); window.__lab.setMode('floor'); }); await p.page.waitForTimeout(500); await c.send('HeapProfiler.collectGarbage'); const u = await c.send('Runtime.getHeapUsage'), i = (await p.probe()).info; return { mb: u.usedSize / 1e6, back: (u.backingStorageSize ?? 0) / 1e6, geo: i.geometries, tex: i.textures }; };
  for (let k = 0; k < 4; k++) await round(k); const a = await read(); for (let k = 0; k < 8; k++) await round(k); const b = await read();
  p.note = `ヒープ ${a.mb.toFixed(1)}→${b.mb.toFixed(1)} MB, バッファ ${a.back.toFixed(1)}→${b.back.toFixed(1)} MB, 形状 ${a.geo}→${b.geo}, テクスチャ ${a.tex}→${b.tex}`;
  ok(b.mb < a.mb * 1.25 + 3 && b.geo <= a.geo + 3 && b.tex <= a.tex + 3, 'メモリが増えている: ' + p.note);
});

// SHARD=1/2 のように書くと、全体を等分した一部だけを実行する
const [sk, sn] = (process.env.SHARD ?? '1/1').split('/').map(Number);
const list = cases.filter((c) => !only.length || only.some((o) => c.name.includes(o))).filter((_, i) => i % sn === sk - 1), par = Number(process.env.PAR ?? 4), queue = [...list];
if (process.env.LIST) { console.log(list.map((c) => c.name).join('\n')); process.exit(0); }
const br = await launch(); let fail = 0; const t0 = Date.now();
await Promise.all(Array.from({ length: par }, async () => {
  for (let c; (c = queue.shift()); ) {
    const ctx = await br.newContext(c.mobile ? { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true } : { viewport: { width: 1280, height: 760 } }), page = await ctx.newPage(), log = [], p = new P(page, log), s = Date.now();
    page.on('console', (m) => { if (c.allow?.test(m.text())) return; if (/WebGPU is not available, running under WebGL2/.test(m.text())) return; if (m.type() === 'error' || (m.type() === 'warning' && /WebGPU|GPU 物理|validation/i.test(m.text()))) log.push(m.text().slice(0, 300)); }); page.on('pageerror', (e) => log.push(e.message));
    try { await c.fn(p); ok(log.length === 0, 'コンソールエラー: ' + log[0]); console.log(`合格  ${c.name} (${((Date.now() - s) / 1000).toFixed(1)}s)${p.note ? ' — ' + p.note : ''}`); }
    catch (e) { fail++; console.log(`失敗  ${c.name}: ${e.message.split('\n')[0]} ${log.slice(0, 2).join(' | ')}`); await page.screenshot({ path: `${OUT}/fail-${cases.indexOf(c)}.png` }).catch(() => {}); }
    await ctx.close();
  }
}));
await br.close(); console.log(`\n${list.length - fail}/${list.length} 合格 (${((Date.now() - t0) / 1000).toFixed(0)}s)`); process.exit(fail ? 1 : 0);
