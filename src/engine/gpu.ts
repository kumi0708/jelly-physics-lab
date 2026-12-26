import WGSL from '../gpu/solver.wgsl?raw';
import type { Command, WorldConfig } from '../physics/types';
import { BOUNDS, BROAD_EVERY, G_UNIT, World, type Frame } from '../physics/world';
import { StepClock } from './cpu';
import { FRAME_STRIDE, packFrames, unpackFrames, type Engine } from './types';

const KINDS: Record<Frame['kind'], number> = { box: 0, cyl: 1, capsule: 2, sphere: 3, anchor: 4 };
const FRAME_F32 = 28;
const MAX_SUB = 40;
/** 読み戻しを待たずに投入してよいバッチ数 */
const IN_FLIGHT = 2;
/** 各パイプラインが使うバインディング番号 */
const USES: Record<string, number[]> = {
  integrate: [0, 1, 2, 3, 4, 13], addImpulse: [0, 3, 18], attachments: [0, 1, 2, 4, 10, 13, 14], applyAcc: [0, 1, 10],
  distances: [0, 1, 2, 4, 6], volumes: [0, 1, 4, 7], shapes: [0, 1, 8, 9, 10], applyShapes: [0, 1, 2, 4, 10],
  triNormals: [0, 1, 10, 16], finishNormals: [0, 5, 10], clearGrid: [11], insertGrid: [0, 1, 5, 11, 12],
  points: [0, 1, 2, 4, 5, 10, 11, 12, 15], selfPairs: [0, 1, 2, 4, 5, 10, 11, 12, 15], solids: [0, 1, 2, 4, 10, 13, 15],
  finish: [0, 1, 2, 3], bodyPass: [0, 1, 3, 4, 15, 17],
};
/** R (範囲とフレーム番号) を参照するパイプライン */
const RANGED = new Set(['integrate', 'attachments', 'distances', 'volumes', 'shapes', 'solids', 'bodyPass']);

/** 計算の投入: 名前, 要素数, 範囲表の行, サブステップ, ワークグループの大きさ */
export type Run = (name: string, items: number, row?: number, s?: number, size?: number) => void;

interface Slot { buf: GPUBuffer; size: number }

/** 追加のシェーダー (NeDO) を足すときの指定 */
export interface GpuExtra { enable: string; code: string; uses: Record<string, number[]>; ranged: string[]; readonly: number[]; uniform: number[]; optional?: string[] }

export async function createGpuPipelines(device: GPUDevice, extra?: GpuExtra): Promise<Map<string, GPUComputePipeline>> {
  const uses = { ...USES, ...extra?.uses }, ranged = new Set([...RANGED, ...(extra?.ranged ?? [])]), uniform = [0, ...(extra?.uniform ?? [])], ro = [4, 7, 13, 14, 16, 18, ...(extra?.readonly ?? [])];
  if (device.limits.maxStorageBuffersPerShaderStage < 8) throw new Error('ストレージバッファの上限が不足しています');
  const module = device.createShaderModule({ code: (extra?.enable ?? '') + WGSL + (extra?.code ?? ''), label: extra ? 'jelly-nedo' : 'jelly-xpbd' });
  const info = await module.getCompilationInfo();
  const err = info.messages.filter((m) => m.type === 'error').map((m) => `${m.lineNum}: ${m.message}`);
  if (err.length) throw new Error(err.join('\n'));
  const names = Object.keys(uses).filter((n) => !extra?.optional?.includes(n));
  const made = await Promise.all(names.map((entryPoint) => {
    const buf = (b: number): GPUBindGroupLayoutEntry => ({ binding: b, visibility: GPUShaderStage.COMPUTE, buffer: { type: uniform.includes(b) ? 'uniform' : ro.includes(b) ? 'read-only-storage' : 'storage' } });
    const g0 = device.createBindGroupLayout({ entries: uses[entryPoint].map(buf) });
    const g1 = device.createBindGroupLayout({ entries: ranged.has(entryPoint) ? [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } }] : [] });
    return device.createComputePipelineAsync({ label: entryPoint, layout: device.createPipelineLayout({ bindGroupLayouts: [g0, g1] }), compute: { module, entryPoint } });
  }));
  return new Map(names.map((n, i) => [n, made[i]]));
}

/**
 * WebGPU Compute で XPBD を解くエンジン。
 * 描画と同じ GPUDevice を使い、結果は非同期で読み戻して表示用の World へ写す。
 * 治具の運動と命令の解釈は CPU 側の World (sim) を共用する。
 */
export class GpuEngine implements Engine {
  readonly kind: 'gpu' | 'nedo' = 'gpu';
  readonly label: string = 'WebGPU Compute XPBD (WGSL)';
  protected uses: Record<string, number[]> = USES;
  protected ranged = RANGED;
  world!: World;
  hits = new Float32Array(7);
  physMs = 0; contactCount = 0; recoveries = 0;
  protected sim!: World;
  private cfg!: WorldConfig;
  private clock = new StepClock();
  private bufs: GPUBuffer[] = [];
  private groups = new Map<string, GPUBindGroup>();
  private rangeGroups = new Map<string, GPUBindGroup>();
  private params!: GPUBuffer; private framesBuf!: GPUBuffer; private rangeBuf!: GPUBuffer; private impulse!: GPUBuffer; private attachBuf!: GPUBuffer; private restBuf!: GPUBuffer;
  protected pos!: GPUBuffer; private vel!: GPUBuffer; private prev!: GPUBuffer; private stats!: GPUBuffer;
  private free: Slot[] = [];
  private inflight = 0;
  private pending = 0;
  private gen = 0;
  private frameData = new Float32Array(0);
  private rangeData = new ArrayBuffer(0);
  private align = 256;
  private seen = { attach: -1, mats: -1, cloth: 0 };
  private ready: { x: Float32Array; f: Float32Array; t: number; sub: number; active: boolean; lift: number } | null = null;
  private query: { set: GPUQuerySet; res: GPUBuffer } | null = null;
  private lost = false;

  constructor(protected device: GPUDevice, private pipes: Map<string, GPUComputePipeline>, cfg: WorldConfig, private onFail: (why: string) => void, setup?: (e: GpuEngine) => void) {
    setup?.(this);
    this.align = device.limits.minUniformBufferOffsetAlignment;
    if (device.features.has('timestamp-query')) {
      this.query = { set: device.createQuerySet({ type: 'timestamp', count: 2 }), res: device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) };
    }
    void device.lost.then((i) => { if (!this.lost) { this.lost = true; this.onFail(i.message); } });
    this.reset(cfg);
  }

  /** 派生クラスが刻み幅などを差し替える */
  protected tune(cfg: WorldConfig): WorldConfig { return cfg; }
  /** 派生クラスが使うバッファを足す。[番号 → バッファ] に書き込む */
  protected extend(_at: Record<number, GPUBuffer>): void {}

  protected make(size: number, usage: number, data?: ArrayBufferView): GPUBuffer {
    const b = this.device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage: usage | GPUBufferUsage.COPY_DST });
    if (data) this.device.queue.writeBuffer(b, 0, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
    this.bufs.push(b); return b;
  }

  reset(cfg: WorldConfig): void {
    this.cfg = structuredClone(cfg);
    this.gen++; this.pending = 0; this.clock.acc = 0; this.ready = null; this.inflight = 0; this.hits.fill(0);
    this.bufs.forEach((b) => b.destroy()); this.bufs = []; this.free = []; this.groups.clear(); this.rangeGroups.clear();
    const c = this.tune(cfg); this.world = new World(c); this.sim = new World(c);
    this.upload();
  }

  private upload(): void {
    const w = this.sim, n = w.n, S = GPUBufferUsage.STORAGE, C = GPUBufferUsage.COPY_SRC;
    const v4 = (f: (i: number, o: Float32Array) => void) => { const a = new Float32Array(n * 4); for (let i = 0; i < n; i++) f(i, a.subarray(i * 4, i * 4 + 4)); return a; };
    this.pos = this.make(n * 16, S | C, v4((i, o) => o.set(w.x.subarray(i * 3, i * 3 + 3))));
    this.prev = this.make(n * 16, S, v4((i, o) => { o.set(w.x.subarray(i * 3, i * 3 + 3)); o[3] = w.group[i]; }));
    this.vel = this.make(n * 16, S | C, v4((i, o) => o.set(w.v.subarray(i * 3, i * 3 + 3))));
    this.restBuf = this.make(n * 16, S, this.restData());
    const surf = new Uint8Array(n); w.bodies.forEach((b) => b.surface.forEach((i) => (surf[i] = 1)));
    const nrm = this.make(n * 16, S, v4((i, o) => { o.set(w.normals.subarray(i * 3, i * 3 + 3)); o[3] = surf[i]; }));

    const ne = w.edgeL.length, eb = new ArrayBuffer(ne * 32), eu = new Uint32Array(eb), ef = new Float32Array(eb);
    for (let e = 0; e < ne; e++) { eu[e * 8] = w.edgeIJ[e * 2]; eu[e * 8 + 1] = w.edgeIJ[e * 2 + 1]; eu[e * 8 + 2] = w.edgeMat[e]; ef[e * 8 + 3] = w.edgeScale[e]; ef[e * 8 + 4] = w.edgeL[e]; ef[e * 8 + 5] = w.edgeL0[e]; }
    const edges = this.make(eb.byteLength, S, eu);
    const nt = w.tetV0.length, tb = new ArrayBuffer(nt * 32), tu = new Uint32Array(tb), tf = new Float32Array(tb);
    for (let t = 0; t < nt; t++) { tu.set(w.tetIdx.subarray(t * 4, t * 4 + 4), t * 8); tf[t * 8 + 4] = w.tetV0[t]; tu[t * 8 + 5] = w.tetBody[t]; }
    const tets = this.make(tb.byteLength, S, tu);

    const all = w.bodies.flatMap((b, id) => b.clusters.map((c) => ({ c, id }))), nm = all.reduce((s, a) => s + a.c.nodes.length, 0);
    const mb = new ArrayBuffer(nm * 32), mf = new Float32Array(mb), mu = new Uint32Array(mb), cb = new ArrayBuffer(all.length * 32), cf = new Float32Array(cb), cu = new Uint32Array(cb);
    let o = 0;
    all.forEach(({ c, id }, k) => {
      cu[k * 8] = o; cu[k * 8 + 1] = c.nodes.length; cu[k * 8 + 2] = id; cf[k * 8 + 3] = c.weight; cf[k * 8 + 7] = 1;
      for (let i = 0; i < c.nodes.length; i++, o++) { mf.set(c.rest.subarray(i * 3, i * 3 + 3), o * 8); mf[o * 8 + 3] = c.mass[i]; mf.set(c.rest0.subarray(i * 3, i * 3 + 3), o * 8 + 4); mu[o * 8 + 7] = c.nodes[i]; }
    });
    const members = this.make(mb.byteLength, S, mf), clusters = this.make(cb.byteLength, S, cf);
    const acc = this.make(n * 16, S), heads = this.make(4096 * 2 * 4, S), next = this.make(n * 4, S);
    this.stats = this.make(24 * 4, S | C);
    const tri = new Uint32Array([...w.bodies[0].surfTris, ...w.bodies[1].surfTris]), tris = this.make(tri.byteLength, S, tri);
    const bs = new Float32Array(5 * 8); for (const s of [0, 1, 2]) bs[s * 8 + 4] = 1;
    const bstate = this.make(bs.byteLength, S, bs);
    this.impulse = this.make(n * 16, S);
    this.attachBuf = this.make(w.attCount * 32, S);
    this.params = this.make(4 * 12 + 16 * 20, GPUBufferUsage.UNIFORM);
    this.framesBuf = this.make(MAX_SUB * w.frames.length * FRAME_F32 * 4, S); this.frameData = new Float32Array(MAX_SUB * w.frames.length * FRAME_F32);

    const at: Record<number, GPUBuffer> = { 0: this.params, 1: this.pos, 2: this.prev, 3: this.vel, 4: this.restBuf, 5: nrm, 6: edges, 7: tets, 8: members, 9: clusters, 10: acc, 11: heads, 12: next, 13: this.framesBuf, 14: this.attachBuf, 15: this.stats, 16: tris, 17: bstate, 18: this.impulse };
    this.extend(at);
    for (const [name, p] of this.pipes) this.groups.set(name, this.device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: this.uses[name].map((b) => ({ binding: b, resource: { buffer: at[b] } })) }));

    // 範囲表: 1 サブステップで使う範囲 × 最大サブステップ数
    this.plan = this.buildPlan(all.length);
    const rows = this.plan.length + this.clothPlan.length + 6;
    this.rangeData = new ArrayBuffer(rows * MAX_SUB * this.align);
    this.rangeBuf = this.make(this.rangeData.byteLength, GPUBufferUsage.UNIFORM);
    for (const name of this.ranged) this.rangeGroups.set(name, this.device.createBindGroup({ layout: this.pipes.get(name)!.getBindGroupLayout(1), entries: [{ binding: 0, resource: { buffer: this.rangeBuf, size: 16 } }] }));
    const bytes = n * 32 + 96 + 16;
    for (let i = 0; i < IN_FLIGHT; i++) this.free.push({ buf: this.make(bytes, GPUBufferUsage.MAP_READ), size: bytes });
    this.seen = { attach: -1, mats: -1, cloth: w.rev.cloth };
  }

  private plan: { pipe: string; first: number; count: number }[] = [];
  private clothPlan: { pipe: string; first: number; count: number }[] = [];
  private nClusters = 0;
  private buildPlan(nc: number): { pipe: string; first: number; count: number }[] {
    const w = this.sim, seq = (pipe: string, o: number[]) => o.slice(0, -1).map((first, i) => ({ pipe, first, count: o[i + 1] - first })).filter((r) => r.count > 0);
    this.nClusters = nc;
    this.clothPlan = w.cloth ? seq('distances', w.clothEdgeColors) : [];
    return [...seq('distances', w.edgeColors), ...seq('volumes', w.tetColors)];
  }

  private restData(): Float32Array {
    const w = this.sim, a = new Float32Array(w.n * 4);
    w.bodies.forEach((b) => { for (let i = 0; i < b.count; i++) a.set(b.topo.rest.subarray(i * 3, i * 3 + 3), (b.offset + i) * 4); });
    if (w.cloth) for (let i = 0; i < w.cloth.count; i++) { a[(w.clothOffset + i) * 4] = w.cloth.rest[i * 3]; a[(w.clothOffset + i) * 4 + 2] = w.cloth.rest[i * 3 + 2]; }
    w.frames.forEach((f, k) => { if (f.dyn >= 0) a[f.dyn * 4] = k; });
    for (let i = 0; i < w.n; i++) a[i * 4 + 3] = w.w[i];
    return a;
  }

  /** 剛体減衰と衝突則を何ステップごとに行うか */
  protected passEvery = BROAD_EVERY;
  /** 材質が変わったときに呼ばれる */
  protected onMaterials(): void {}
  private writeParams(): void {
    const w = this.sim, b = new ArrayBuffer(4 * 12 + 16 * 20), f = new Float32Array(b), u = new Uint32Array(b), c = w.common;
    f[0] = w.h; f[1] = -G_UNIT * c.gravity; u[2] = w.n; u[3] = w.clothOffset; u[4] = w.ropeOffset; u[5] = w.clothActive ? 1 : 0; u[6] = w.frames.length; u[7] = (w.bodies[0].surfTris.length + w.bodies[1].surfTris.length) / 3;
    f.set([...BOUNDS, 0], 8);
    const cl = w.cloth, sp = cl ? 2.1 * Math.max(cl.spec.width / (cl.nx - 1), cl.spec.depth / (cl.nz - 1)) : 0;
    f.set([c.clothFriction, cl?.thickness ?? 0, cl?.selfDist ?? 0, sp * sp], 12);
    w.mats.forEach((m, i) => f.set([m.alpha, m.tau, m.scale, m.plasticRate, m.yield, 0, 0, 0], 16 + i * 8));
    w.bodies.forEach((q, i) => f.set([q.smAlpha, q.bulkInv, q.size, q.rigidDamp, w.jelly[i].friction, w.jelly[i].restitution, w.jelly[i].mass, Math.max(0.21, q.topo.spacing * 1.9) * Math.max(0.85, q.size), q.offset, q.count, q.topo.spacing, this.passEvery], 64 + i * 12));
    this.device.queue.writeBuffer(this.params, 0, b);
  }

  private writeFrame(s: number): void {
    const w = this.sim, N = w.frames.length, a = this.frameData, u = new Uint32Array(a.buffer);
    w.frames.forEach((f, k) => {
      const o = (s * N + k) * FRAME_F32;
      a.set(f.pos, o); a[o + 3] = KINDS[f.kind]; a.set(f.quat, o + 4); a.set(f.ppos, o + 8); a[o + 11] = f.round; a.set(f.pquat, o + 12);
      a.set(f.half, o + 16); a[o + 19] = f.friction;
      u[o + 20] = f.collide ? f.mask : 0; u[o + 21] = f.attachOn ? 1 : 0; u[o + 22] = f.dyn >= 0 ? f.dyn + 1 : 0; u[o + 23] = f.restitution > 0 ? 1 : 0;
      a[o + 24] = f.acc; a[o + 25] = f.drag; a[o + 26] = f.yMin; a[o + 27] = f.yMax;
    });
  }

  apply(c: Command): void {
    const cmd = c.type === 'common' ? { ...c, params: this.tune({ ...this.cfg, common: c.params }).common } : c;
    if (cmd.type === 'jelly' || cmd.type === 'common' || cmd.type === 'exp') this.world.apply(cmd);
    // sim.v は「次のバッチで足す速度」として使う。0 から始めて命令が足した分だけを送る
    this.sim.apply(cmd);
  }

  advance(dt: number): boolean {
    this.pending = Math.min(this.pending + this.clock.take(dt, this.sim.h), MAX_SUB);
    if (this.pending > 0 && this.free.length > 0) this.submit();
    return this.consume();
  }
  stepExact(n: number): void { this.pending = Math.min(MAX_SUB, this.pending + n); if (this.free.length) this.submit(); }

  private started = false;
  private submit(): void {
    const { device: d, sim: w } = this, q = d.queue, n = Math.min(this.pending, MAX_SUB), NF = w.frames.length;
    this.pending = 0;
    if (!this.started || this.w0 !== w) { w.v.fill(0); this.w0 = w; this.started = true; this.revP = w.rev.particles; }
    const enc = d.createCommandEncoder();
    if (w.rev.cloth !== this.seen.cloth) { this.seen.cloth = w.rev.cloth; this.writeCloth(); }

    // 治具を先に全サブステップ分動かし、姿勢を並べて送る
    const kick: number[] = [], active = w.clothActive;
    for (let s = 0; s < n; s++) {
      w.advanceFrames(); this.writeFrame(s);
      if (w.rev.particles !== this.revP) { this.revP = w.rev.particles; kick.push(s); }
      w.t += w.h; w.sub++;
    }
    q.writeBuffer(this.framesBuf, 0, this.frameData, 0, n * NF * FRAME_F32);
    if (kick.length) {
      const a = new Float32Array(w.n * 4); for (let i = 0; i < w.n; i++) a.set(w.v.subarray(i * 3, i * 3 + 3), i * 4);
      q.writeBuffer(this.impulse, 0, a); w.v.fill(0);
    }
    if (w.rev.mats !== this.seen.mats) { this.seen.mats = w.rev.mats; q.writeBuffer(this.restBuf, 0, this.restData() as Float32Array<ArrayBuffer>); this.onMaterials(); }
    if (w.rev.attach !== this.seen.attach) {
      this.seen.attach = w.rev.attach;
      const b = new ArrayBuffer(w.attCount * 32), f = new Float32Array(b), i = new Int32Array(b);
      for (let k = 0; k < w.attCount; k++) { i[k * 8] = w.attP[k]; i[k * 8 + 1] = w.attF[k]; f[k * 8 + 2] = w.attK[k]; f.set(w.attL.subarray(k * 3, k * 3 + 3), k * 8 + 4); }
      q.writeBuffer(this.attachBuf, 0, b);
    }
    this.writeParams();

    // 範囲表: 同じ範囲でもサブステップごとに参照するフレームが違う
    const rows = [...this.plan, ...this.clothPlan], base = rows.length, per = base + 6, u = new Uint32Array(this.rangeData), fl = new Float32Array(this.rangeData), st = this.align / 4;
    const extra = [{ first: 0, count: w.attCount }, { first: 0, count: this.nClusters }, { first: 0, count: w.n }, { first: 0, count: 0 }, { first: 0, count: 1 }, { first: 0, count: 2 }];
    for (let s = 0; s < n; s++) for (let r = 0; r < per; r++) {
      const e = r < base ? rows[r] : extra[r - base], o = (s * per + r) * st;
      u[o] = e.first; u[o + 1] = e.count; u[o + 2] = s * NF; fl[o + 3] = w.t - (n - 1 - s) * w.h;
    }
    q.writeBuffer(this.rangeBuf, 0, this.rangeData, 0, n * per * this.align);
    enc.clearBuffer(this.stats, 0, 32);

    const pass = enc.beginComputePass(this.query ? { timestampWrites: { querySet: this.query.set, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined);
    let cur = '';
    const run = (name: string, items: number, row = -1, s = 0, size = 64) => {
      if (cur !== name) { pass.setPipeline(this.pipes.get(name)!); pass.setBindGroup(0, this.groups.get(name)!); cur = name; if (row < 0) pass.setBindGroup(1, this.empty(name)); }
      if (row >= 0) pass.setBindGroup(1, this.rangeGroups.get(name)!, [(s * per + row) * this.align]);
      pass.dispatchWorkgroups(Math.ceil(items / size));
    };
    const N = w.n, sub0 = w.sub - n, dynamic = w.frames.some((f) => f.dyn >= 0);
    for (let s = 0; s < n; s++) {
      if (s === kick[0]) run('addImpulse', N);
      this.record(run, s, sub0 + s, base, active, dynamic);
    }
    pass.end();

    const slot = this.free.pop()!, gen = this.gen, t0 = performance.now();
    enc.copyBufferToBuffer(this.pos, 0, slot.buf, 0, N * 16); enc.copyBufferToBuffer(this.vel, 0, slot.buf, N * 16, N * 16); enc.copyBufferToBuffer(this.stats, 0, slot.buf, N * 32, 96);
    if (this.query) { enc.resolveQuerySet(this.query.set, 0, 2, this.query.res, 0); enc.copyBufferToBuffer(this.query.res, 0, slot.buf, N * 32 + 96, 16); }
    q.submit([enc.finish()]); this.inflight++;
    const frames = new Float32Array(NF * FRAME_STRIDE); packFrames(w, frames);
    const snap = { t: w.t, sub: w.sub, active: w.clothActive, lift: w.clothLift };
    slot.buf.mapAsync(GPUMapMode.READ).then(() => {
      if (gen !== this.gen) return;
      const src = slot.buf.getMappedRange(), data = new Float32Array(src.slice(0, N * 32)), hits = new Int32Array(src.slice(N * 32, N * 32 + 32)), src0 = src.slice(N * 32 + 80, N * 32 + 96);
      let ms = performance.now() - t0;
      if (this.query) { const ts = new BigInt64Array(src.slice(N * 32 + 96, N * 32 + 112)); const g = Number(ts[1] - ts[0]) / 1e6; if (g > 0 && g < 1000) ms = g; }
      slot.buf.unmap(); this.inflight--; this.free.push(slot);
      this.physMs += ((ms / n) * (1 / 60 / w.h) - this.physMs) * 0.1;
      this.onStats(new Float32Array(src0));
      let sum = 0; for (let i = 0; i < 7; i++) { this.hits[i] = hits[i] / n; if (i) sum += this.hits[i]; }
      this.contactCount = Math.round(sum + this.hits[0]);
      this.ready = { x: data, f: frames, ...snap };
    }).catch((e) => { if (gen === this.gen && !this.lost) this.onFail(String(e)); });
  }
  /** 1 サブステップぶんの計算を並べる。base は範囲表の追加行 [固定点, クラスタ, 全粒子, 0, 1, 2] の先頭 */
  protected record(run: Run, s: number, sub: number, base: number, active: boolean, dynamic: boolean): void {
    const w = this.sim, N = w.n, NJ = w.clothOffset, NC = w.ropeOffset, iters = active ? w.clothIters : 0;
    if (sub % BROAD_EVERY === 0) { run('triNormals', this.triCount()); run('finishNormals', NJ); run('clearGrid', 8192); run('insertGrid', NC); }
    run('integrate', N, base + 2, s);
    run('attachments', w.attCount, base, s);
    if (dynamic) run('applyAcc', N);
    this.plan.forEach((r, k) => { if (r.pipe === 'distances') run(r.pipe, r.count, k, s); });
    for (let k = 0; k < iters; k++) this.clothPlan.forEach((r, j) => run(r.pipe, r.count, this.plan.length + j, s));
    this.plan.forEach((r, k) => { if (r.pipe === 'volumes') run(r.pipe, r.count, k, s); });
    run('shapes', this.nClusters, base + 1, s, 1); run('applyShapes', NJ);
    this.recordContacts(run, s, base, active, dynamic);
    run('finish', N);
    if ((sub + 1) % BROAD_EVERY === 0) run('bodyPass', 1, base + 3, s, 1);
  }
  protected recordContacts(run: Run, s: number, base: number, active: boolean, dynamic: boolean): void {
    const w = this.sim, m = active ? w.ropeOffset : w.clothOffset;
    run('points', m); run('selfPairs', m); run('applyAcc', w.n); run('solids', w.n, base + 2, s);
    if (dynamic) run('applyAcc', w.n);
  }
  private w0: World | null = null;
  private revP = 0;
  protected triCount(): number { return (this.sim.bodies[0].surfTris.length + this.sim.bodies[1].surfTris.length) / 3; }
  private empties = new Map<string, GPUBindGroup>();
  private empty(name: string): GPUBindGroup { let g = this.empties.get(name); if (!g) { g = this.device.createBindGroup({ layout: this.pipes.get(name)!.getBindGroupLayout(1), entries: [] }); this.empties.set(name, g); } return g; }

  /** 布をかけ直したときは、布の範囲だけ位置と速度を上書きする */
  protected onStats(_v: Float32Array): void {}
  protected writeCloth(): void {
    const w = this.sim, c = w.cloth; if (!c) return;
    const a = new Float32Array(c.count * 4), p = new Float32Array(c.count * 4), o = w.clothOffset;
    for (let i = 0; i < c.count; i++) { a.set(w.x.subarray((o + i) * 3, (o + i) * 3 + 3), i * 4); p.set(a.subarray(i * 4, i * 4 + 3), i * 4); p[i * 4 + 3] = 2; }
    const q = this.device.queue; q.writeBuffer(this.pos, o * 16, a); q.writeBuffer(this.prev, o * 16, p); q.writeBuffer(this.vel, o * 16, new Float32Array(c.count * 4));
  }

  private consume(): boolean {
    const r = this.ready; if (!r) return false; this.ready = null;
    const { world: w, sim } = this, N = w.n; let bad = 0;
    for (let i = 0; i < N; i++) {
      const a = i * 4, b = i * 3, v = (N + i) * 4;
      w.x[b] = r.x[a]; w.x[b + 1] = r.x[a + 1]; w.x[b + 2] = r.x[a + 2]; w.v[b] = r.x[v]; w.v[b + 1] = r.x[v + 1]; w.v[b + 2] = r.x[v + 2];
      bad += w.x[b] + w.x[b + 1] + w.x[b + 2] + w.v[b];
    }
    if (!Number.isFinite(bad)) { const k = this.recoveries + 1; this.reset(this.cfg); this.recoveries = k; return false; }
    // つかみや布の持ち上げは最新の位置を基準にする。布をかけ直す途中の値では上書きしない
    if (sim.rev.cloth === this.seen.cloth) sim.x.set(w.x); else sim.x.set(w.x.subarray(0, w.clothOffset * 3));
    unpackFrames(w, r.f); w.t = r.t; w.sub = r.sub; w.clothActive = r.active; w.clothLift = r.lift;
    for (const f of w.frames) if (f.dyn >= 0) f.pos[1] = w.x[f.dyn * 3 + 1];
    return true;
  }

  dispose(): void { this.lost = true; this.gen++; this.bufs.forEach((b) => b.destroy()); this.query?.set.destroy(); this.query?.res.destroy(); }
}
