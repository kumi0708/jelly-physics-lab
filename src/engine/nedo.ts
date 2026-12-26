import WGSL from '../gpu/nedo.wgsl?raw';
import { LAYERS, parseWeights, type LayerName, type Weights } from '../nedo/network';
import { buildProblem, COMP_CLOTH, CONTACT_K, CONTACT_R, MAX_SCALE, NEDO_ITERS, NEDO_STEPS, SLIP, START_SCALE, updateProblem, type Problem } from '../nedo/problem';
import type { WorldConfig } from '../physics/types';
import { G_UNIT, type World } from '../physics/world';
import { createGpuPipelines, GpuEngine, type GpuExtra, type Run } from './gpu';

const USES: Record<string, number[]> = {
  nPrepare: [0, 1, 2, 3, 4, 13, 22, 29], nPins: [0, 1, 13, 14, 22, 29], nSurf: [0, 1, 2, 5, 11, 12, 30],
  nTets: [0, 1, 7, 10, 20, 28], nEdges: [0, 1, 2, 6, 10, 20, 31], nPlanes: [0, 1, 2, 4, 10, 20, 30], nAttach: [0, 1, 4, 10, 13, 14, 29],
  nVertex: [0, 1, 2, 4, 10, 13, 20, 21, 29], nPlate: [0, 1, 4, 10, 13, 20, 26, 29], nNorm: [0, 15, 20, 21, 23, 29],
  nEncode: [0, 2, 20, 21, 22, 23, 24, 25, 27, 29], nBlock: [0, 20, 24, 25, 26, 27], nScale: [0, 20, 23, 24, 25],
  nApply: [0, 1, 2, 20, 21, 22, 23, 26, 27, 29], nCap: [20, 23], nPlastic: [0, 1, 7, 20, 28],
};
const RANGED = ['nPrepare', 'nPins', 'nAttach', 'nVertex', 'nPlate', 'nNorm'];

/** 行列は 4×4 の塊 (4 行 × 4 列、列優先) に、ベクトルは 4 要素ずつに詰め直す */
export function packWeights(W: Weights): { data: Float32Array<ArrayBuffer>; offsets: Record<LayerName, number> } {
  const out: number[] = [], offsets = {} as Record<LayerName, number>;
  const vec = (v: Float32Array) => { const n = Math.ceil(v.length / 16) * 16; for (let i = 0; i < n; i++) out.push(v[i] ?? 0); };
  for (const name of Object.keys(LAYERS) as LayerName[]) {
    const l = W[name]; offsets[name] = out.length / 16;
    if (l.in === 1) vec(l.w);
    else for (let r = 0; r < l.out; r += 4) for (let c = 0; c < l.in; c += 4) for (let k = 0; k < 4; k++) for (let q = 0; q < 4; q++) out.push(r + q < l.out && c + k < l.in ? l.w[(r + q) * l.in + c + k] : 0);
    vec(l.b);
  }
  return { data: new Float32Array(out), offsets };
}

/** 半精度のビット列へ (最も近い値に丸める)。Float16Array の無いブラウザでも動くよう自前で変換する */
export function toHalf(v: Float32Array): Uint16Array<ArrayBuffer> {
  const out = new Uint16Array(v.length);
  for (let i = 0; i < v.length; i++) {
    const a = Math.abs(v[i]), sign = v[i] < 0 ? 0x8000 : 0;
    if (a < 2 ** -14) { out[i] = sign | Math.round(a * 2 ** 24); continue; }
    const e = Math.min(15, Math.floor(Math.log2(a)));
    out[i] = sign | Math.min(0x7bff, ((e + 15) << 10) + Math.round((a / 2 ** e - 1) * 1024));
  }
  return out;
}

export interface NedoKit { pipes: Map<string, GPUComputePipeline>; weights: Float32Array<ArrayBuffer> | Uint16Array<ArrayBuffer>; half: boolean }

/** 重みの読み込みとパイプラインの作成。使うと決まったときに 1 回だけ行う */
export async function loadNedo(device: GPUDevice): Promise<NedoKit> {
  const res = await fetch(`${import.meta.env.BASE_URL}nedo/weights.bin`); if (!res.ok) throw new Error(`NeDO の重みを読み込めません (${res.status})`);
  const { data, offsets } = packWeights(parseWeights(await res.arrayBuffer()));
  const half = device.features.has('shader-f16'), t = half ? 'f16' : 'f32';
  const head = `alias S = ${t};\nalias V4 = vec4<${t}>;\nalias M4 = mat4x4<${t}>;\n` + (Object.keys(LAYERS) as LayerName[]).map((n) => `const W_${n.toUpperCase()} = ${offsets[n]}u;\n`).join('');
  const extra: GpuExtra = { enable: half ? 'enable f16;\n' : '', code: '\n' + head + WGSL, uses: USES, ranged: RANGED, readonly: [24, 27, 31], uniform: [20], optional: ['integrate', 'attachments', 'distances', 'volumes', 'shapes', 'applyShapes'] };
  return { pipes: await createGpuPipelines(device, extra), weights: half ? toHalf(data) : data, half };
}

/**
 * 学習済みニューラルソルバー NeDO で陰的 Euler の 1 ステップを解くエンジン。
 * 位置を直接直す XPBD と違い、エネルギーの勾配をネットワークに渡し、返ってきた更新量を足すことを繰り返す。
 * 残った食い込みだけは、公式の DAT の代わりに XPBD 版と同じ接触の補正で取り除く。
 */
export class NedoEngine extends GpuEngine {
  override readonly kind = 'nedo';
  override readonly label = 'WebGPU Compute NeDO (学習済みネットワーク)';
  note = '';
  // 親のコンストラクタの中で代入されるので、初期化で消えないよう宣言だけにする
  declare private prob: Problem;
  declare private nbuf: GPUBuffer; declare private kbuf: GPUBuffer; declare private hist: GPUBuffer;

  constructor(device: GPUDevice, private kit: NedoKit, cfg: WorldConfig, onFail: (why: string) => void) {
    super(device, kit.pipes, cfg, onFail, (e) => { const n = e as NedoEngine; n.kit = kit; n.passEvery = 1; n.uses = { ...n.uses, ...USES }; n.ranged = new Set([...n.ranged, ...RANGED].filter((k) => kit.pipes.has(k))); });
  }

  protected override tune(cfg: WorldConfig): WorldConfig { return { ...cfg, common: { ...cfg.common, substeps: NEDO_STEPS } }; }

  protected override extend(at: Record<number, GPUBuffer>): void {
    const w = this.sim, n = w.n, S = GPUBufferUsage.STORAGE, p = (this.prob = buildProblem(w)), g = p.graph;
    this.nbuf = at[20] = this.make(144, GPUBufferUsage.UNIFORM);
    at[21] = this.make(n * 16, S);
    this.hist = at[22] = this.make(n * 48, S); this.device.queue.writeBuffer(this.hist, n * 32, this.fallStart(w, 0, n));
    const c = new Float32Array(4 * 8); for (let k = 0; k < 4; k++) c.fill(Math.log(START_SCALE), k * 8, k * 8 + 3);
    at[23] = this.make(c.byteLength, S, c);
    at[24] = this.make(this.kit.weights.byteLength, S, this.kit.weights);
    at[25] = this.make(n * 24 * 3 * (this.kit.half ? 8 : 16), S); at[26] = this.make(n * 16, S);
    const csr = new Uint32Array(n + 1 + g.nbr.length + n); csr.set(g.row); csr.set(g.nbr, n + 1); csr.set(g.comp, n + 1 + g.nbr.length);
    at[27] = this.make(csr.byteLength, S, csr);
    const nt = w.tetV0.length, dm = new Float32Array(nt * 24); for (let i = 0; i < nt * 3; i++) for (const o of [0, nt * 12]) dm.set(p.dmInv.subarray(i * 3, i * 3 + 3), o + i * 4);
    at[28] = this.make(dm.byteLength, S, dm);
    at[29] = this.make(n * 16, S); at[30] = this.make(Math.max(1, w.ropeOffset) * 2 * 112, S);
    this.kbuf = at[31] = this.make(p.springK.byteLength, S);
    this.onMaterials();
  }

  /** 前ステップの速度の初期値。最初のステップは自由落下とみなす */
  private fallStart(w: World, from: number, count: number): Float32Array<ArrayBuffer> {
    const a = new Float32Array(count * 4), g = G_UNIT * w.common.gravity * w.h;
    for (let i = 0; i < count; i++) { a.set(w.v.subarray((from + i) * 3, (from + i) * 3 + 3), i * 4); a[i * 4 + 1] += g; }
    return a;
  }
  protected override writeCloth(): void { super.writeCloth(); const w = this.sim; if (w.cloth) this.device.queue.writeBuffer(this.hist, (w.n * 2 + w.clothOffset) * 16, this.fallStart(w, w.clothOffset, w.cloth.count)); }

  protected override onMaterials(): void {
    const w = this.sim, p = this.prob; updateProblem(w, p);
    const b = new ArrayBuffer(144), f = new Float32Array(b), u = new Uint32Array(b);
    p.lame.forEach((l, i) => f.set(l, i * 4));
    w.bodies.forEach((q, i) => { const r = w.ropes.find((k) => k.body === i); u.set([q.offset, q.count, r?.start ?? 0, r?.count ?? 0], 8 + i * 4); });
    u.set([w.clothOffset, w.cloth?.count ?? 0, 0, 0], 8 + COMP_CLOTH * 4);
    f.set([CONTACT_K, CONTACT_R, SLIP, MAX_SCALE], 20);
    u.set([w.tetV0.length, w.edgeL.length, w.n + 1, w.n + 1 + p.graph.nbr.length], 24);
    this.device.queue.writeBuffer(this.nbuf, 0, b); this.device.queue.writeBuffer(this.kbuf, 0, p.springK as Float32Array<ArrayBuffer>);
  }

  protected override record(run: Run, s: number, _sub: number, base: number, active: boolean, dynamic: boolean): void {
    const w = this.sim, N = w.n, m = active ? w.ropeOffset : w.clothOffset, comps = active ? 3 : 2, live = !active && w.ropeOffset === N ? m : N;
    run('nPrepare', N, base + 2, s); run('nPins', w.attCount, base, s);
    run('triNormals', this.triCount()); run('finishNormals', w.clothOffset); run('clearGrid', 8192); run('insertGrid', m); run('nSurf', m);
    for (let k = 0; k < NEDO_ITERS; k++) {
      run('nTets', w.tetV0.length); run('nEdges', w.edgeL.length); run('nPlanes', m * 2); run('nAttach', w.attCount, base, s); run('nVertex', N, base + 2, s);
      run('nNorm', comps, base + (k === 0 ? 4 : k === NEDO_ITERS - 1 ? 5 : 3), s, 1);
      run('nEncode', live, -1, 0, 4); run('nBlock', live, -1, 0, 4); run('nScale', comps, -1, 0, 1);
      if (dynamic) run('nPlate', w.frames.length, base + 2, s, 16);
      run('nApply', N); run('nCap', 1, -1, 0, 1);
    }
    this.recordContacts(run, s, base, active, dynamic);
    run('finish', N); if (w.mats[0].plasticRate + w.mats[1].plasticRate > 0) run('nPlastic', w.tetV0.length);
    run('bodyPass', 1, base + 3, s, 1);
  }

  /** 最初と最後の反復での勾配の大きさ */
  protected override onStats(v: Float32Array): void {
    const r = [v[2] / v[0], v[3] / v[1]].filter((q) => Number.isFinite(q) && q > 0);
    if (r.length) this.note = `${NEDO_ITERS} 反復で勾配が ${r.map((q) => `1/${Math.max(1, 1 / q).toFixed(0)}`).join(' , ')}`;
  }
}
