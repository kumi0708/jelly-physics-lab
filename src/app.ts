import * as THREE from 'three/webgpu';
import { MainEngine, WorkerEngine } from './engine/cpu';
import { createGpuPipelines, GpuEngine } from './engine/gpu';
import { loadNedo, NedoEngine, type NedoKit } from './engine/nedo';
import type { Engine } from './engine/types';
import { EXPERIMENTS, MODE_ORDER } from './experiments';
import { Input } from './input';
import { Metrics } from './physics/metrics';
import { defaultCommon, defaultJelly, MESH_QUALITY, type QualityId } from './physics/presets';
import type { BodyId, CommonParams, JellyParams, ModeId, WorldConfig } from './physics/types';
import { CLOTH_COLOR } from './render/clothView';
import { DEBUG_LAYERS, DebugView, type DebugLayer } from './render/debugView';
import { Orbit } from './render/orbit';
import { Stage } from './render/stage';
import { choice, h, slider, swatches, toggle, type Slider } from './ui/dom';
import { Graph } from './ui/graph';
import { icon, ui } from './ui/icons';
import { JellyPanel } from './ui/jellyPanel';

declare const __BUILD__: string;

const COMMON: { key: keyof CommonParams; label: string; min: number; max: number; step: number; fmt: (v: number) => string; group: string }[] = [
  { key: 'gravity', label: '重力', min: 0, max: 3, step: 0.05, fmt: (v) => `${v.toFixed(2)} G`, group: '環境' },
  { key: 'speed', label: 'シミュレーション速度', min: 0.05, max: 2, step: 0.05, fmt: (v) => `×${v.toFixed(2)}`, group: '環境' },
  { key: 'substeps', label: '物理演算の精度', min: 0, max: 24, step: 1, fmt: (v) => (v ? `${v} 分割` : '品質に従う'), group: '環境' },
  { key: 'tilt', label: '実験台の傾斜', min: 0, max: 45, step: 1, fmt: (v) => `${v}°`, group: '装置' },
  { key: 'vibFreq', label: '振動周波数', min: 0.5, max: 12, step: 0.1, fmt: (v) => `${v.toFixed(1)} Hz`, group: '装置' },
  { key: 'vibAmp', label: '振動振幅', min: 0, max: 0.2, step: 0.005, fmt: (v) => `${(v * 80).toFixed(1)} mm`, group: '装置' },
  { key: 'vibDuration', label: '振動時間', min: 1, max: 30, step: 0.5, fmt: (v) => `${v.toFixed(1)} s`, group: '装置' },
  { key: 'clothStiffness', label: '布の硬さ', min: 0, max: 100, step: 1, fmt: String, group: '布' },
  { key: 'clothStretch', label: '布の伸縮性', min: 0, max: 100, step: 1, fmt: String, group: '布' },
  { key: 'clothFriction', label: '布の摩擦', min: 0, max: 1.5, step: 0.01, fmt: (v) => v.toFixed(2), group: '布' },
  { key: 'clothWeight', label: '布の重量', min: 0.2, max: 6, step: 0.1, fmt: (v) => `${Math.round(v * 120)} g`, group: '布' },
  { key: 'holeSize', label: 'ネットの穴', min: 0.26, max: 0.62, step: 0.02, fmt: (v) => `${Math.round(v * 80)} mm`, group: '布' },
];

type QSel = QualityId | 'auto';
/** 布の色見本 */
const CLOTH_SWATCH = [CLOTH_COLOR, '#ffffff', '#f2b8c6', '#d8453e', '#f0b93a', '#6fae7a', '#4f8fd0', '#2b3f66', '#3a3a3e'];
export type EnginePref = 'auto' | 'cpu' | 'gpu';
export type SolverId = 'xpbd' | 'nedo';
/** Auto のとき GPU 物理を使うか。計測した環境では Worker の CPU 版の方が速かったため使わない (README の計測表) */
const AUTO_GPU = false;

/** 画面全体の状態と、物理・描画・UI の橋渡し */
export class App {
  mode: ModeId = 'floor';
  jelly: [JellyParams, JellyParams] = [defaultJelly(0), defaultJelly(1)];
  common = defaultCommon();
  private exp: Partial<Record<ModeId, Record<string, number>>> = {};
  engine!: Engine;
  stage!: Stage;
  debug!: DebugView;
  metrics = new Metrics();
  orbit = new Orbit();
  private input!: Input;
  private qSel: QSel = 'auto';
  private quality: QualityId = 'medium';
  private scale = 1;
  private paused = false;
  private slow = false;
  private sync = false;
  private both = false;
  private lab = false;
  private fps = 60;
  private frameMs = 16;
  private last = 0;
  private hud = 0;
  private lowFor = 0;
  private renderer!: THREE.WebGPURenderer;
  private canvas!: HTMLCanvasElement;
  private rebuildTimer = 0;
  private rec: MediaRecorder | null = null;
  frames = 0;
  /** 最初のコマが一色のままだった (描画に失敗している) */
  blank = false;

  // UI
  private root: HTMLElement;
  private panels!: [JellyPanel, JellyPanel];
  private modeBtns = new Map<ModeId, HTMLButtonElement>();
  private dockExp!: HTMLElement;
  private commonSl = new Map<keyof CommonParams, Slider>();
  private commonRows = new Map<keyof CommonParams, HTMLElement>();
  private vibDir!: { set(v: string): void; el: HTMLElement };
  private status!: HTMLElement;
  private stats!: HTMLElement;
  private toastEl!: HTMLElement;
  private playBtn!: HTMLButtonElement;
  private slowT!: { set(v: boolean): void; el: HTMLButtonElement };
  private clothT!: { set(v: boolean): void; el: HTMLButtonElement };
  private graphs = [new Graph('deform', '変形率 %'), new Graph('wobble', '揺れ mm')] as const;
  private gpuName = '取得できません';

  constructor(root: HTMLElement, public prefEngine: EnginePref, public solver: SolverId = 'xpbd') { this.root = root; }

  async start(renderer: THREE.WebGPURenderer, canvas: HTMLCanvasElement, q: QSel, onProgress: (ratio: number) => void): Promise<void> {
    this.renderer = renderer; this.canvas = canvas; this.qSel = q;
    const touch = matchMedia('(pointer: coarse)').matches || innerWidth < 820, gpu = (renderer.backend as any).isWebGPUBackend;
    this.quality = q === 'auto' ? (touch ? 'low' : gpu ? 'high' : 'medium') : q;
    this.gpuName = gpuInfo(renderer);
    this.quality = this.solverQuality(); this.engine = await this.makeEngine();
    const back = this.solverQuality(); if (back !== this.quality) { this.quality = back; this.engine.reset(this.config()); }
    this.stage = new Stage(renderer, this.quality);
    this.debug = new DebugView(this.stage.scene);
    this.stage.rebuild(this.engine.world);
    this.input = new Input(canvas, this.orbit, { engine: () => this.engine, stage: () => this.stage, both: () => this.both, onInteract: () => this.toastEl.classList.remove('on') });
    this.buildUi();
    this.setMode(this.mode, true);
    addEventListener('resize', () => this.resize()); this.resize();
    addEventListener('keydown', this.key);
    document.addEventListener('visibilitychange', () => { this.last = 0; });
    this.toast(touch ? 'なぞってつかむ・タップで押す・2本指で視点' : 'ドラッグでつかむ・クリックで押す・右ドラッグで視点', 9000);
    if (this.nedoWhy) { this.toast(this.nedoWhy, 9000); this.nedoWhy = null; }
    this.orbit.update(this.stage.camera, 1); this.started = true;
    await this.prepare(onProgress);
    // 起動画面を消す前に実際に描いて、絵が出ていることを確かめる
    await new Promise<void>((ok, ng) => { const f = (t: number) => { try { this.tick(t); if (this.frames < 3) { requestAnimationFrame(f); return; } this.blank = isBlank(canvas); ok(); } catch (e) { ng(e); } }; requestAnimationFrame(f); });
    renderer.setAnimationLoop(this.tick);
  }

  config(): WorldConfig {
    return { mode: this.mode, jelly: this.jelly, common: this.common, exp: this.expParams(), mesh: MESH_QUALITY[this.quality] };
  }
  private expParams(): Record<string, number> {
    const d: Record<string, number> = {};
    for (const p of EXPERIMENTS[this.mode].params) d[p.key] = p.default;
    return { ...d, ...this.exp[this.mode] };
  }

  private gpuPipes: Map<string, GPUComputePipeline> | null = null;
  /** GPU 物理が使えない理由。null なら使える (またはまだ試していない) */
  private gpuWhy: string | null = null;
  private nedoKit: NedoKit | null = null;
  private nedoWhy: string | null = null;
  /** Auto で NeDO のために品質を下げている間だけ、元の品質を覚えておく */
  private autoBase: QualityId | null = null;
  private switching = 0;
  private solverSel?: { set(v: string): void; el: HTMLElement };
  private engineSel?: { set(v: string): void; el: HTMLElement };

  private async makeEngine(): Promise<Engine> {
    const be = this.renderer.backend as any;
    if (!be.isWebGPUBackend) this.gpuWhy = 'この環境では WebGPU を使えないため、CPU で計算しています';
    if (this.solver === 'nedo') {
      if (!be.isWebGPUBackend) this.nedoWhy = 'NeDO には WebGPU が必要です。このブラウザでは使えないため、XPBD で計算しています';
      else try {
        this.nedoKit ??= await loadNedo(be.device as GPUDevice); this.nedoWhy = null;
        return new NedoEngine(be.device, this.nedoKit, this.config(), (why) => { this.nedoWhy = `NeDO が停止したため XPBD に切り替えました (${why})`; console.warn(this.nedoWhy); this.solver = 'xpbd'; void this.switchEngine(); });
      } catch (e) { this.nedoWhy = `NeDO を開始できないため、XPBD で計算しています (${(e as Error).message})`; console.warn(this.nedoWhy); }
      this.solver = 'xpbd';
    }
    if (this.wantsGpu() && !this.gpuWhy) {
      try {
        this.gpuPipes ??= await createGpuPipelines(be.device as GPUDevice);
        return new GpuEngine(be.device, this.gpuPipes, this.config(), (why) => { this.gpuWhy = `GPU 物理が停止したため CPU に切り替えました (${why})`; console.warn(this.gpuWhy); void this.switchEngine(); });
      } catch (e) { this.gpuWhy = `GPU 物理を開始できないため CPU で計算しています (${(e as Error).message})`; console.warn(this.gpuWhy); }
    }
    return this.makeCpuEngine();
  }
  private wantsGpu(): boolean { return this.prefEngine === 'gpu' || (this.prefEngine === 'auto' && AUTO_GPU); }

  /** 計算装置を切り替える。実験は初期状態からやり直す */
  private async switchEngine(): Promise<void> {
    const id = ++this.switching; this.input?.cancelAll();
    this.root.classList.add('busy');
    const next = await this.makeEngine();
    // 準備の間にもう一度切り替えられたら、新しい方に任せる
    if (id !== this.switching) { next.dispose(); return; }
    this.root.classList.remove('busy');
    const old = this.engine; this.engine = next; old.dispose();
    const q = this.solverQuality(); if (q !== this.quality) { this.scale = 1; this.lowFor = 0; this.frames = Math.min(this.frames, 6); this.rebuildStage(q); if (this.solver === 'nedo') this.toast('NeDO は計算が重いため、品質を low にしました (Auto)'); } else this.afterReset();
    this.solverSel?.set(this.solver); if (this.nedoWhy) { this.toast(this.nedoWhy, 6000); this.nedoWhy = null; }
    this.engineSel?.set(this.prefEngine); if (this.gpuWhy && this.prefEngine === 'gpu') this.toast(this.gpuWhy, 6000);
  }

  /** Auto のとき、計算の重い NeDO は low で動かし、XPBD に戻したら元の品質へ戻す */
  private solverQuality(): QualityId {
    if (this.qSel !== 'auto') { this.autoBase = null; return this.quality; }
    if (this.solver === 'nedo') { this.autoBase ??= this.quality; return 'low'; }
    const q = this.autoBase ?? this.quality; this.autoBase = null; return q;
  }

  private makeCpuEngine(): Engine {
    const cfg = this.config();
    try { return new WorkerEngine(cfg, (e) => { console.warn('Worker 物理を開始できません:', e); this.engine.dispose(); this.engine = new MainEngine(this.config()); this.afterReset(); }); } catch { return new MainEngine(cfg); }
  }

  // ---- 操作 ----

  setMode(m: ModeId, jump = false): void {
    this.mode = m;
    this.modeBtns.forEach((b, k) => { const on = k === m; b.setAttribute('aria-pressed', String(on)); if (on) b.scrollIntoView({ block: 'nearest', inline: 'center' }); });
    const c = EXPERIMENTS[m].camera; this.orbit.setHome(c.pos, c.target, jump);
    this.buildDock(); this.reset();
  }

  reset(): void {
    clearTimeout(this.rebuildTimer); this.input?.cancelAll();
    this.engine.reset(this.config()); this.afterReset();
  }
  private afterReset(): void { this.metrics.reset(); this.stage.rebuild(this.engine.world); this.stage.cloth.setColor(this.clothColor); this.clothT?.set(this.engine.world.clothActive); if (this.started) void this.prepare(); }

  private clothColor = CLOTH_COLOR;
  private started = false;
  /** 用意中の世代。0 なら描画してよい */
  private preparing = 0;
  private prepareGen = 0;
  /** 場面に必要なシェーダーを用意し終えるまで描画と物理を待たせる。待つ間も画面と操作は固まらない */
  private async prepare(onProgress?: (ratio: number) => void): Promise<void> {
    const gen = (this.preparing = ++this.prepareGen), late = window.setTimeout(() => this.root.classList.add('busy'), 250);
    try { await Promise.race([this.stage.compile(this.engine.world, onProgress), new Promise((r) => setTimeout(r, 45000))]); } catch (e) { console.warn('シェーダーの事前準備に失敗しました:', e); }
    clearTimeout(late);
    if (gen === this.preparing) { this.preparing = 0; this.last = 0; this.root.classList.remove('busy'); }
  }
  private resetSoon(): void { clearTimeout(this.rebuildTimer); this.rebuildTimer = window.setTimeout(() => this.reset(), 160); }

  private changeJelly(id: BodyId, p: JellyParams, rebuild: boolean): void {
    this.jelly[id] = p;
    this.pushJelly(id);
    if (this.sync) { const o = (1 - id) as BodyId; this.jelly[o] = { ...p, color: this.jelly[o].color }; this.panels[o].set(this.jelly[o]); this.pushJelly(o); }
    if (rebuild) this.reset();
  }
  private pushJelly(id: BodyId): void { this.engine.apply({ type: 'jelly', body: id, params: this.jelly[id] }); this.stage.jellies[id].setParams(this.jelly[id]); }

  private copyTo(from: BodyId): void {
    const to = (1 - from) as BodyId, shape = this.jelly[to].shape !== this.jelly[from].shape;
    this.jelly[to] = { ...this.jelly[from], color: this.jelly[to].color };
    this.panels[to].set(this.jelly[to]); this.pushJelly(to); if (shape) this.reset();
    this.toast(`${from ? '右' : '左'}の設定を${from ? '左' : '右'}へコピーしました（色はそのまま）`);
  }
  private swap(): void {
    this.jelly = [this.jelly[1], this.jelly[0]];
    this.panels.forEach((p, i) => { p.set(this.jelly[i]); this.pushJelly(i as BodyId); }); this.reset();
    this.toast('左右の設定を入れ替えました');
  }

  private setCommon(k: keyof CommonParams, v: number): void {
    this.common = { ...this.common, [k]: v };
    if (k === 'speed') return;
    this.engine.apply({ type: 'common', params: this.common });
    if (k === 'holeSize' && this.mode === 'net') this.resetSoon();
  }

  private action(id: string): void {
    if (id === 'restart') { this.reset(); return; }
    if (id === 'unpin') { this.engine.apply({ type: 'unpin', on: true }); return; }
    this.engine.apply({ type: 'action', name: id });
  }

  private setPaused(v: boolean): void { this.paused = v; this.playBtn.innerHTML = ui(v ? 'play' : 'pause'); this.playBtn.title = v ? '再生 (Space)' : '一時停止 (Space)'; this.playBtn.setAttribute('aria-label', v ? '再生' : '一時停止'); }

  private setQuality(q: QSel): void {
    this.qSel = q; this.scale = 1; this.lowFor = 0;
    const next: QualityId = q === 'auto' ? this.solverQuality() : q; if (q !== 'auto') this.autoBase = null;
    if (next !== this.quality) this.rebuildStage(next);
    this.resize();
  }
  private rebuildStage(q: QualityId): void {
    this.quality = q; const on = this.debug.on;
    this.stage.dispose(); this.stage = new Stage(this.renderer, q);
    this.debug = new DebugView(this.stage.scene); this.debug.on = on;
    this.resize(); this.reset();
  }

  private key = (e: KeyboardEvent): void => {
    if (e.metaKey || e.ctrlKey || e.altKey || (e.target as HTMLElement).closest?.('select, input[type=color]')) return;
    const k = e.key.toLowerCase();
    if (k === ' ') { if ((e.target as HTMLElement).tagName === 'BUTTON') return; this.setPaused(!this.paused); e.preventDefault(); }
    else if (k === '.') { this.setPaused(true); this.engine.stepExact(Math.round(1 / 60 / this.engine.world.h)); }
    else if (k === 'r') this.reset(); else if (k === 'c') this.orbit.reset(); else if (k === 'h') this.setUi(this.root.classList.contains('bare'));
    else if (k === 's') { this.slow = !this.slow; this.slowT.set(this.slow); } else if (k === 'f') this.fullscreen();
  };
  private fullscreen(): void { if (document.fullscreenElement) void document.exitFullscreen(); else void document.documentElement.requestFullscreen?.().catch(() => this.toast('この環境では全画面表示を使えません')); }
  private setUi(show: boolean): void { this.root.classList.toggle('bare', !show); this.resize(); }

  private record(btn: HTMLButtonElement): void {
    if (this.rec) { this.rec.stop(); return; }
    if (!this.canvas.captureStream || typeof MediaRecorder === 'undefined') { this.toast('この環境では録画を使えません'); return; }
    const type = ['video/mp4;codecs=avc1.640028', 'video/webm;codecs=vp9', 'video/webm'].find((t) => MediaRecorder.isTypeSupported(t));
    const r = new MediaRecorder(this.canvas.captureStream(60), { mimeType: type, videoBitsPerSecond: 16e6 }), parts: Blob[] = [];
    r.ondataavailable = (e) => parts.push(e.data);
    r.onstop = () => {
      const a = h('a', { href: URL.createObjectURL(new Blob(parts, { type: r.mimeType })), download: `jelly-lab-${this.mode}.${r.mimeType.includes('mp4') ? 'mp4' : 'webm'}` }); a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 10000); this.rec = null; btn.setAttribute('aria-pressed', 'false'); this.toast('録画を保存しました');
    };
    r.start(); this.rec = r; btn.setAttribute('aria-pressed', 'true'); this.toast('録画中です。もう一度押すと保存します');
  }

  private toastT = 0;
  toast(t: string, ms = 2600): void { this.toastEl.textContent = t; this.toastEl.classList.add('on'); clearTimeout(this.toastT); this.toastT = window.setTimeout(() => this.toastEl.classList.remove('on'), ms); }

  // ---- 画面 ----

  private buildUi(): void {
    const host = { change: (i: BodyId, p: JellyParams, r: boolean) => this.changeJelly(i, p, r), copyTo: (i: BodyId) => this.copyTo(i) };
    this.panels = [new JellyPanel(0, this.jelly[0], host), new JellyPanel(1, this.jelly[1], host)];
    this.status = h('button', { type: 'button', class: 'status', 'aria-expanded': 'false', title: '実行環境の詳細', onclick: () => this.root.classList.toggle('stats-on') });
    this.stats = h('dl', { class: 'stats' });
    const modes = h('nav', { class: 'modes', 'aria-label': '実験モード' }, ...MODE_ORDER.map((m) => {
      const b = h('button', { type: 'button', title: EXPERIMENTS[m].hint, 'data-mode': m, onclick: () => this.setMode(m) }, h('span', { html: icon(m) }), EXPERIMENTS[m].label); this.modeBtns.set(m, b); return b;
    }));
    this.toastEl = h('div', { class: 'toast', role: 'status' });

    const ib = (k: Parameters<typeof ui>[0], label: string, fn: (b: HTMLButtonElement) => void) => { const b = h('button', { type: 'button', class: 'ib', 'aria-label': label, title: label, html: ui(k), onclick: () => fn(b) }); return b; };
    this.playBtn = ib('pause', '一時停止', () => this.setPaused(!this.paused));
    this.slowT = toggle('スロー', false, (v) => { this.slow = v; }, '1/8 倍速 (S)');
    const orbitB = ib('orbit', '自動で視点を回す', (b) => { this.orbit.auto = !this.orbit.auto; b.setAttribute('aria-pressed', String(this.orbit.auto)); });
    const transport = h('div', { class: 'transport' },
      this.playBtn, ib('step', 'コマ送り (.)', () => { this.setPaused(true); this.engine.stepExact(Math.round(1 / 60 / this.engine.world.h)); }), ib('reset', '実験をリセット (R)', () => this.reset()), this.slowT.el,
      h('i', { class: 'sep' }), ib('camera', '視点をリセット (C)', () => { this.orbit.auto = false; orbitB.setAttribute('aria-pressed', 'false'); this.orbit.reset(); }), orbitB, ib('rec', '録画', (b) => this.record(b)), ib('full', '全画面 (F)', () => this.fullscreen()), ib('hide', 'UIを隠す (H)', () => this.setUi(false)));

    // 共通パラメータ
    const groups = ['環境', '装置', '布'].map((g) => h('fieldset', {}, h('legend', {}, g), ...COMMON.filter((c) => c.group === g).map((c) => {
      const s = slider({ ...c, value: this.common[c.key], onInput: (v) => this.setCommon(c.key, v) }); this.commonSl.set(c.key, s); this.commonRows.set(c.key, s.el); return s.el;
    })));
    this.vibDir = choice({ label: '振動方向', options: [['0', '上下'], ['1', '左右'], ['2', '前後'], ['3', '円']], value: String(this.common.vibDir), onPick: (v) => this.setCommon('vibDir', Number(v)) });
    this.commonRows.set('vibDir', this.vibDir.el); groups[1].append(this.vibDir.el);
    const qsel = choice({ label: '描画と物理の品質', options: [['auto', 'Auto'], ['low', 'Low'], ['medium', 'Medium'], ['high', 'High'], ['ultra', 'Ultra']], value: this.qSel, onPick: (v) => this.setQuality(v as QSel) });
    this.solverSel = choice({ label: '物理の解き方', options: [['xpbd', 'XPBD'], ['nedo', 'NeDO']], value: this.solver, onPick: (v) => { this.solver = v as SolverId; void this.switchEngine(); } });
    this.engineSel = choice({ label: 'XPBD の計算装置', options: [['auto', 'Auto'], ['cpu', 'CPU'], ['gpu', 'GPU']], value: this.prefEngine, onPick: (v) => { this.prefEngine = v as EnginePref; void this.switchEngine(); } });
    const common = h('section', { class: 'panel drawer common', 'aria-label': '共通設定' }, h('header', {}, h('h2', {}, '共通設定'), h('button', { type: 'button', class: 'link', onclick: () => this.restoreDefaults() }, 'すべて初期値へ')),
      h('div', { class: 'scroll cols' }, h('fieldset', {}, h('legend', {}, 'ソルバー'), this.solverSel.el, h('p', { class: 'note' }, 'NeDO は学習済みニューラルネットで変形を解きます（WebGPU が必要）。')), ...groups, h('fieldset', {}, h('legend', {}, '品質'), qsel.el, this.engineSel.el)));

    // 技術可視化
    const layers = (Object.keys(DEBUG_LAYERS) as DebugLayer[]).map((k) => toggle(DEBUG_LAYERS[k], false, (v) => { if (v) this.debug.on.add(k); else this.debug.on.delete(k); }).el);
    const lab = h('section', { class: 'panel drawer labview', 'aria-label': '技術可視化' }, h('header', {}, h('h2', {}, '技術可視化'), h('span', { class: 'legend' }, h('i', { class: 'a' }), '左', h('i', { class: 'b' }), '右')),
      h('div', { class: 'scroll' }, h('div', { class: 'graphs' }, ...this.graphs.map((g) => g.el)), h('div', { class: 'layers' }, ...layers)));

    const tabs = [['a', '左'], ['b', '右'], ['common', '共通設定'], ['lab', '技術可視化']] as const;
    const tabBtns = tabs.map(([k, t]) => h('button', { type: 'button', class: 'tab', 'data-tab': k, 'aria-pressed': 'false', onclick: () => this.openTab(this.root.dataset.open === k ? '' : k) }, t));
    this.clothT = toggle('布', false, (v) => this.engine.apply({ type: 'cloth', on: v }), '布をかける・外す');
    this.root.append(h('div', { class: 'wait', role: 'status' }, '装置を準備しています'));
    this.dockExp = h('div', { class: 'exp' });
    const pairTools = h('div', { class: 'pairtools' },
      toggle('同時につかむ', false, (v) => { this.both = v; }, '片方をつかむと、もう片方の同じ位置も一緒に動かします').el,
      toggle('設定を同期', false, (v) => { this.sync = v; if (v) this.copyTo(0); }, '片方を変えると、もう片方にも同じ物性を設定します').el,
      h('button', { type: 'button', class: 'btn', onclick: () => this.swap() }, '左右を入れ替え'));

    this.root.append(
      h('div', { class: 'top' }, h('div', { class: 'title' }, h('h1', {}, 'ぷるぷるゼリー実験室'), h('p', {}, 'Jelly Physics Lab'), this.status, this.stats), modes),
      this.panels[0].el, this.panels[1].el, common, lab, this.toastEl,
      h('div', { class: 'dock panel' }, this.dockExp, h('div', { class: 'bar' }, transport, pairTools, h('div', { class: 'tabs' }, ...tabBtns))),
      h('button', { type: 'button', class: 'showui', onclick: () => this.setUi(true) }, 'UIを表示'));
    this.openTab('');
  }

  private openTab(k: string): void {
    this.root.dataset.open = k; this.lab = k === 'lab'; this.root.classList.toggle('lab-on', this.lab);
    this.root.querySelectorAll<HTMLElement>('.tab').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.tab === k)));
    if (!this.lab && this.debug) { this.debug.on.clear(); this.root.querySelectorAll('.layers .tog').forEach((b) => b.setAttribute('aria-pressed', 'false')); }
    this.resize();
  }

  private restoreDefaults(): void {
    this.jelly = [defaultJelly(0), defaultJelly(1)]; this.common = defaultCommon(); this.exp = {};
    this.panels.forEach((p, i) => p.set(this.jelly[i])); this.commonSl.forEach((s, k) => s.set(this.common[k])); this.vibDir.set(String(this.common.vibDir));
    this.clothColor = CLOTH_COLOR; this.buildDock(); this.reset(); this.toast('すべての設定を初期値に戻しました');
  }

  /** 実験ごとの説明・操作・固有パラメータ */
  private buildDock(): void {
    const e = EXPERIMENTS[this.mode], cur = this.expParams();
    const set = (k: string, v: number, rebuild?: boolean) => { this.exp[this.mode] = { ...this.exp[this.mode], [k]: v }; if (rebuild) this.resetSoon(); else this.engine.apply({ type: 'exp', params: this.expParams() }); };
    const quick = e.commons.filter((k) => COMMON.some((c) => c.key === k) && k !== 'gravity').slice(0, 3);
    const clothy = e.clothToggle || this.mode === 'net';
    const nodes: (Node | null)[] = [
      h('div', { class: 'what' }, h('h2', {}, `${e.label}実験`), h('p', {}, e.hint)),
      h('div', { class: 'acts' }, ...e.actions.map((a) => h('button', { type: 'button', class: a.primary ? 'btn go' : 'btn', 'data-act': a.id, onclick: () => this.action(a.id) }, a.label)),
        e.actions.some((a) => a.id === 'shake') ? null : h('button', { type: 'button', class: 'btn', 'data-act': 'shake', onclick: () => this.action('shake') }, 'ゆらす'),
        e.clothToggle ? this.clothT.el : null),
      e.params.length + quick.length || clothy ? h('div', { class: 'expp' }, ...e.params.map((p) => p.options
        ? choice({ label: p.label, options: p.options.map((t, i) => [String(i), t] as [string, string]), value: String(cur[p.key]), onPick: (v) => set(p.key, Number(v), p.rebuild) }).el
        : slider({ ...p, value: cur[p.key], fmt: (v) => `${+v.toFixed(2)}${p.unit ?? ''}`, onInput: (v) => set(p.key, v, p.rebuild) }).el),
      ...quick.map((k) => { const c = COMMON.find((q) => q.key === k)!; return slider({ ...c, value: this.common[k], onInput: (v) => { this.setCommon(k, v); this.commonSl.get(k)?.set(v); } }).el; }), clothy ? h('div', { class: 'field hue' }, h('span', { class: 'lab' }, '布の色'), swatches({ colors: CLOTH_SWATCH, value: this.clothColor, name: '布の色', onPick: (c) => { this.clothColor = c; this.stage.cloth.setColor(c); } }).el) : null) : null];
    this.dockExp.replaceChildren(...nodes.filter((n): n is Node => n !== null));
    this.commonRows.forEach((el, k) => el.classList.toggle('hot', e.commons.includes(k)));
  }

  // ---- 毎フレーム ----

  resize(): void {
    if (!this.stage) return;
    const w = innerWidth, hgt = innerHeight;
    this.stage.resize(w, hgt, this.scale);
    // UI に隠れない領域の中央へシーンを寄せる
    const top = this.root.querySelector('.top')?.getBoundingClientRect(), dock = this.root.querySelector('.dock')?.getBoundingClientRect(), bare = this.root.classList.contains('bare');
    let y0 = 0, y1 = hgt;
    if (!bare && top && dock) {
      y0 = top.bottom; y1 = dock.top;
      const open = [...this.root.querySelectorAll<HTMLElement>('.drawer, .jelly')].filter((e) => e.getClientRects().length && (w < 820 || e.classList.contains('drawer'))).map((e) => e.getBoundingClientRect().top);
      if (open.length) y1 = Math.min(y1, ...open);
    }
    const off = Math.round(((hgt - (y0 + y1)) / 2) * 0.8), cam = this.stage.camera;
    if (Math.abs(off) > 2) cam.setViewOffset(w, hgt, 0, off, w, hgt); else cam.clearViewOffset();
  }

  private tick = (now: number): void => {
    if (this.preparing) return;
    const real = this.last ? Math.min((now - this.last) / 1000, 0.25) : 1 / 60; this.last = now;
    this.frames++;
    this.fps += (1 / Math.max(real, 1e-3) - this.fps) * 0.06; this.frameMs += (real * 1000 - this.frameMs) * 0.06;
    const w0 = this.engine.world;
    const dt = this.paused ? 0 : Math.min(real, 0.05) * this.common.speed * (this.slow ? 0.125 : 1);
    const fresh = this.engine.advance(dt), w = this.engine.world;
    if (w !== w0) this.stage.rebuild(w);
    if (fresh) {
      if (!this.engine.world.x.some(Number.isNaN)) { this.metrics.update(w, this.engine.hits); this.stage.sync(w); }
    }
    this.orbit.update(this.stage.camera, real);
    const { debug } = this;
    if (this.lab) debug.update(w, this.stage.jellies.map((j) => j.geometry)); else if (debug.on.size === 0) debug.update(w, []);
    this.stage.jellies.forEach((j) => { j.mesh.visible = !debug.hidesJelly; });
    if (debug.hidesCloth) this.stage.cloth.group.visible = false; else this.stage.cloth.group.visible = !!w.cloth && w.clothActive;
    this.stage.render(w, this.orbit.target);
    this.hud += real;
    if (this.hud > 0.2) { this.hud = 0; this.updateHud(); }
    if (this.lab && this.frames % 3 === 0) { const c = this.lineColors(); this.graphs.forEach((g) => g.draw(this.metrics.history, c)); }
    if (this.qSel === 'auto') this.autoQuality(real);
  };

  private lineColors(): [string, string] { return ['#d9600f', '#1c6fd0']; }

  /** 遅い状態が続いたら、まず解像度、次に品質を下げる。勝手に上げて往復することはしない */
  private autoQuality(real: number): void {
    if (this.frames < 90 || document.hidden) return;
    this.lowFor = this.fps < 45 ? this.lowFor + real : Math.max(0, this.lowFor - real);
    if (this.lowFor < 1.8) return;
    this.lowFor = 0;
    if (this.scale > 0.75) { this.scale = this.scale > 0.9 ? 0.85 : 0.7; this.resize(); return; }
    const order: QualityId[] = ['low', 'medium', 'high', 'ultra'], i = order.indexOf(this.quality);
    if (i > 0) { this.scale = 1; this.rebuildStage(order[i - 1]); this.frames = 0; this.toast(`動作を優先して品質を ${order[i - 1]} に下げました`); }
  }

  private updateHud(): void {
    const e = this.engine, w = e.world;
    this.panels.forEach((p, i) => p.metrics(this.metrics.now[i]));
    this.status.innerHTML = `<b>${Math.round(this.fps)}</b> FPS<span>${this.stage.backend}</span><span>${e.kind === 'nedo' ? 'NeDO' : e.kind === 'gpu' ? 'GPU物理' : 'CPU物理'}</span>`;
    if (this.clothT.el.isConnected) this.clothT.set(w.clothActive && w.clothLift < 0);
    this.stage.lab.scope.draw(this.metrics.history, ['#ff8f42', '#5fabff']);
    if (!this.root.classList.contains('stats-on')) return;
    const rows: [string, string][] = [
      ['FPS', this.fps.toFixed(1)], ['Frame Time', `${this.frameMs.toFixed(2)} ms`], ['Physics Time', `${e.physMs.toFixed(2)} ms / frame`],
      ['Rendering', this.stage.backend], ['Physics', e.label], ...(e.note ? [['Solver', e.note] as [string, string]] : []), ['GPU', this.gpuName],
      ['Particles', w.activeParticles.toLocaleString()], ['Constraints', (w.constraintCount - w.contacts.count + e.contactCount).toLocaleString()],
      ['Substep', `${(w.h * 1000).toFixed(2)} ms × ${Math.round(1 / 60 / w.h)}`], ['Quality', `${this.quality}${this.qSel === 'auto' ? ' (Auto)' : ''} / 解像度 ${Math.round(this.scale * 100)}%`],
      ['復旧回数', String(e.recoveries)], ['Build', __BUILD__],
    ];
    this.stats.replaceChildren(...rows.flatMap(([k, v]) => [h('dt', {}, k), h('dd', {}, v)]));
  }

  /** 自動検証から内部状態を読むための窓口 */
  probe(): Record<string, unknown> {
    const e = this.engine, w = e.world;
    return { mode: this.mode, fps: this.fps, frameMs: this.frameMs, physMs: e.physMs, backend: this.stage.backend, engine: e.kind, quality: this.quality, scale: this.scale, t: w.t, sub: w.sub, particles: w.activeParticles, constraints: w.constraintCount, metrics: this.metrics.now, hits: Array.from(e.hits), cloth: w.clothActive, recoveries: e.recoveries, note: e.note, frames: this.frames, gpu: this.gpuName, info: { ...(this.renderer.info.memory as object) } };
  }
}

/** 描いた直後の Canvas を縮小して読み、色の差がまったく無ければ空とみなす */
function isBlank(c: HTMLCanvasElement): boolean {
  try {
    const t = document.createElement('canvas'); t.width = t.height = 16; const g = t.getContext('2d', { willReadFrequently: true })!; g.drawImage(c, 0, 0, 16, 16);
    const d = g.getImageData(0, 0, 16, 16).data; let lo = 255, hi = 0; for (let i = 0; i < d.length; i += 4) { lo = Math.min(lo, d[i]); hi = Math.max(hi, d[i]); }
    return hi - lo < 8;
  } catch { return false; }
}

function gpuInfo(r: THREE.WebGPURenderer): string {
  const b = r.backend as any;
  try {
    if (b.isWebGPUBackend) { const i = b.device?.adapterInfo; return [i?.vendor, i?.architecture, i?.description].filter(Boolean).join(' ') || '非公開'; }
    const gl = b.gl as WebGL2RenderingContext, x = gl.getExtension('WEBGL_debug_renderer_info'); return String(gl.getParameter(x ? x.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
  } catch { return '取得できません'; }
}
