import type { Command, WorldConfig } from '../physics/types';
import { World } from '../physics/world';
import type { FromWorker, ToWorker } from './physics.worker';
import { unpackFrames, type Engine } from './types';

/** 1 回の要求で進める上限 (60Hz フレーム数)。処理落ち時は時間を遅らせて追い付き地獄を防ぐ */
const MAX_FRAMES = 2.5;

/** シミュレーション時間をサブステップ数へ変換する固定タイムステップの積算器 */
export class StepClock {
  acc = 0;
  take(dt: number, h: number): number {
    this.acc = Math.min(this.acc + dt, MAX_FRAMES / 60);
    const n = Math.floor(this.acc / h + 1e-6);
    this.acc -= n * h;
    return n;
  }
}

/** Web Worker で CPU 物理を回す。描画スレッドを塞がない */
export class WorkerEngine implements Engine {
  readonly kind = 'cpu-worker';
  readonly label = 'CPU XPBD (Web Worker)';
  world!: World;
  hits = new Float32Array(7);
  physMs = 0; contactCount = 0; recoveries = 0;
  private worker = new Worker(new URL('./physics.worker.ts', import.meta.url), { type: 'module' });
  private gen = 0;
  private busy = false;
  private cmds: Command[] = [];
  private pending = 0;
  private clock = new StepClock();
  private fresh: FromWorker | null = null;
  private spare: { x: Float32Array; v: Float32Array; f: Float32Array } | null = null;

  constructor(cfg: WorldConfig, onError: (e: string) => void) {
    this.worker.onmessage = (e: MessageEvent<FromWorker>) => {
      if (e.data.gen !== this.gen) return;
      this.busy = false; this.fresh = e.data;
      if (this.pending > 0 || this.cmds.length) this.flush();
    };
    this.worker.onerror = (e) => onError(e.message);
    this.reset(cfg);
  }

  reset(cfg: WorldConfig): void {
    this.gen++; this.busy = false; this.cmds = []; this.pending = 0; this.clock.acc = 0; this.fresh = null; this.spare = null;
    this.hits.fill(0); this.recoveries = 0;
    this.world = new World(cfg);
    this.send({ type: 'init', gen: this.gen, cfg });
  }

  private send(m: ToWorker, tr: Transferable[] = []): void { this.worker.postMessage(m, tr); }

  apply(cmd: Command): void {
    this.cmds.push(cmd);
    if (cmd.type === 'jelly' || cmd.type === 'common' || cmd.type === 'exp') this.world.apply(cmd);
    if (!this.busy) this.flush();
  }

  advance(dt: number): boolean {
    this.pending = Math.min(this.pending + this.clock.take(dt, this.world.h), Math.ceil((MAX_FRAMES / 60) / this.world.h));
    const got = this.consume();
    if (!this.busy && (this.pending > 0 || this.cmds.length)) this.flush();
    return got;
  }
  stepExact(n: number): void { this.pending += n; if (!this.busy) this.flush(); }

  private flush(): void {
    const s = this.spare; this.spare = null; this.busy = true;
    this.send({ type: 'step', gen: this.gen, n: this.pending, cmds: this.cmds, ...(s ?? {}) }, s ? [s.x.buffer, s.v.buffer, s.f.buffer] : []);
    this.pending = 0; this.cmds = [];
  }

  private consume(): boolean {
    const m = this.fresh;
    if (!m) return false;
    this.fresh = null;
    const w = this.world;
    w.x.set(m.x); w.v.set(m.v); unpackFrames(w, m.f);
    w.t = m.t; w.sub = m.sub; w.clothActive = m.clothActive; w.clothLift = m.clothLift;
    this.hits.set(m.hits); this.contactCount = m.contacts; this.recoveries = m.recoveries;
    if (m.n > 0) this.physMs += ((m.ms / m.n) * (1 / 60 / w.h) - this.physMs) * 0.1;
    this.spare = { x: m.x, v: m.v, f: m.f };
    return true;
  }

  dispose(): void { this.worker.terminate(); }
}

/** Worker が使えない環境向けに、描画スレッドで同じソルバーを回す */
export class MainEngine implements Engine {
  readonly kind = 'cpu-main';
  readonly label = 'CPU XPBD (メインスレッド)';
  world: World;
  physMs = 0;
  private clock = new StepClock();
  constructor(cfg: WorldConfig) { this.world = new World(cfg); }
  get hits(): Float32Array { return this.world.contacts.hits; }
  get contactCount(): number { return this.world.contacts.count; }
  get recoveries(): number { return this.world.recoveries; }
  reset(cfg: WorldConfig): void { this.world = new World(cfg); this.clock.acc = 0; }
  apply(cmd: Command): void { this.world.apply(cmd); }
  advance(dt: number): boolean { const n = this.clock.take(dt, this.world.h); this.stepExact(n); return n > 0; }
  stepExact(n: number): void {
    if (n <= 0) return;
    const t = performance.now(); this.world.step(n);
    this.physMs += (((performance.now() - t) / n) * (1 / 60 / this.world.h) - this.physMs) * 0.1;
  }
  dispose(): void {}
}
