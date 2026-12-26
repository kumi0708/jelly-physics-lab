/**
 * NeDO (Neural Deformable Optimizer) の推論。
 *
 * Zhou et al., "Neural Deformable Optimizer" (arXiv:2612.31513) の公式実装
 * https://github.com/zhojyu/nedo (Apache-2.0) にある nedo/nn/network.py を TypeScript へ移植した。
 * 重みは公式の checkpoints/2026-12-05.pt を形式だけ変えて使う。追加の学習はしていない。
 * GPU 版 (nedo.wgsl) の正解としても使う。
 */

export const WIDTH = 96;
/** [出力, 入力] の順。weights.bin には 重み, バイアス の順に並ぶ。[n, 1] は LayerNorm */
export const LAYERS = {
  enc0: [96, 9], enc1: [96, 96], norm1: [96, 1], proj: [96, 96], norm2: [96, 1], mlp0: [384, 96], mlp1: [96, 384], normOut: [96, 1],
  dir0: [96, 96], dir1: [3, 96], sc0: [96, 96], sc1: [3, 96],
} as const;
export type LayerName = keyof typeof LAYERS;
export const PARAM_COUNT = Object.values(LAYERS).reduce((s, [o, i]) => s + o * i + o, 0);
export const MIN_LOG_SCALE = -20;
const TINY = 1.17549435e-38;

export interface Layer { w: Float32Array; b: Float32Array; out: number; in: number }
export type Weights = Record<LayerName, Layer>;

export function parseWeights(buf: ArrayBuffer): Weights {
  if (buf.byteLength !== PARAM_COUNT * 4) throw new Error(`NeDO の重みの大きさが違います (${buf.byteLength} B)`);
  const all = new Float32Array(buf), r = {} as Weights; let o = 0;
  for (const [name, [out, inp]] of Object.entries(LAYERS) as [LayerName, readonly [number, number]][]) {
    r[name] = { w: all.subarray(o, o + out * inp), b: all.subarray(o + out * inp, o + out * inp + out), out, in: inp };
    o += out * inp + out;
  }
  return r;
}

/** 頂点の隣接 (自分自身を含む) と、つながった物体ごとの番号 */
export interface Graph { n: number; row: Uint32Array; nbr: Uint32Array; comp: Uint32Array; nComp: number }

export function buildGraph(n: number, pairs: ArrayLike<number>, comp: Uint32Array, nComp: number): Graph {
  const sets = Array.from({ length: n }, (_, i) => new Set([i]));
  for (let e = 0; e < pairs.length; e += 2) { sets[pairs[e]].add(pairs[e + 1]); sets[pairs[e + 1]].add(pairs[e]); }
  const row = new Uint32Array(n + 1); sets.forEach((s, i) => { row[i + 1] = row[i] + s.size; });
  const nbr = new Uint32Array(row[n]); sets.forEach((s, i) => nbr.set([...s].sort((a, b) => a - b), row[i]));
  return { n, row, nbr, comp, nComp };
}

/** 反復の間で引き継ぐ履歴 */
export interface History { grad: Float32Array; update: Float32Array; logScale: Float32Array }
export const newHistory = (n: number, nComp: number, initial = 1e-4): History =>
  ({ grad: new Float32Array(n * 3), update: new Float32Array(n * 3), logScale: new Float32Array(nComp * 3).fill(Math.log(initial)) });

const softClip = (v: number) => 10 * Math.tanh(v / 10);
const silu = (v: number) => v / (1 + Math.exp(-v));
/** PyTorch の既定 (近似なし) と同じ GELU */
const gelu = (v: number) => 0.5 * v * (1 + erf(v * Math.SQRT1_2));
/** 相対誤差 1.2e-7 の erf (Numerical Recipes の erfcc) */
export function erf(x: number): number {
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const c = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? 1 - c : c - 1;
}

function linear(l: Layer, x: Float32Array, y: Float32Array): void {
  const { w, b } = l, m = l.in;
  for (let o = 0, k = 0; o < l.out; o++, k += m) { let s = b[o]; for (let i = 0; i < m; i++) s += w[k + i] * x[i]; y[o] = s; }
}
function layerNorm(l: Layer, x: Float32Array, y: Float32Array): void {
  let m = 0, v = 0; for (let i = 0; i < WIDTH; i++) m += x[i]; m /= WIDTH;
  for (let i = 0; i < WIDTH; i++) v += (x[i] - m) ** 2;
  const s = 1 / Math.sqrt(v / WIDTH + 1e-5);
  for (let i = 0; i < WIDTH; i++) y[i] = (x[i] - m) * s * l.w[i] + l.b[i];
}

/**
 * 1 反復ぶんの推論。勾配 g から各頂点の更新量を求め、履歴を書き換える。
 * active が 0 の物体は計算を省く。scale は物体ごとに独立 (公式の scale_scope: component)。
 */
export function forward(W: Weights, G: Graph, g: Float32Array, pinned: Uint8Array, H: History, active?: Uint8Array): Float32Array {
  const { n, comp, nComp, row, nbr } = G, on = (i: number) => !active || active[comp[i]] === 1;
  const peak = new Float64Array(nComp), sq = new Float64Array(nComp), free = new Float64Array(nComp), size = new Float64Array(nComp);
  for (let i = 0; i < n; i++) {
    const c = comp[i]; size[c]++;
    if (pinned[i]) { g[i * 3] = g[i * 3 + 1] = g[i * 3 + 2] = 0; continue; }
    free[c]++; for (let k = 0; k < 3; k++) peak[c] = Math.max(peak[c], Math.abs(g[i * 3 + k]));
  }
  for (let i = 0; i < n * 3; i++) { const c = comp[(i / 3) | 0]; if (peak[c] > 0) sq[c] += (g[i] / peak[c]) ** 2; }
  const rms = peak.map((p, c) => Math.max(p * Math.sqrt(Math.max(sq[c] / Math.max(1, free[c] * 3), TINY)), TINY));

  const D = WIDTH, h = new Float32Array(n * D), nh = new Float32Array(n * D), f = new Float32Array(9), a = new Float32Array(D), b = new Float32Array(D), big = new Float32Array(4 * D);
  for (let i = 0; i < n; i++) {
    if (!on(i)) continue;
    const c = comp[i], pin = pinned[i];
    for (let k = 0; k < 3; k++) {
      f[k] = softClip(g[i * 3 + k] / rms[c]);
      f[3 + k] = pin ? 0 : softClip(H.grad[i * 3 + k] / rms[c]);
      f[6 + k] = pin ? 0 : softClip(H.update[i * 3 + k] / Math.max(Math.exp(H.logScale[c * 3 + k]), TINY));
    }
    linear(W.enc0, f, a); for (let k = 0; k < D; k++) a[k] = silu(a[k]);
    const hi = h.subarray(i * D, i * D + D); linear(W.enc1, a, hi); layerNorm(W.norm1, hi, nh.subarray(i * D, i * D + D));
  }
  const pool = new Float64Array(nComp * D), dir = new Float32Array(n * 3), o3 = new Float32Array(3);
  for (let i = 0; i < n; i++) {
    if (!on(i)) continue;
    a.fill(0); for (let e = row[i]; e < row[i + 1]; e++) { const j = nbr[e] * D; for (let k = 0; k < D; k++) a[k] += nh[j + k]; }
    const iv = 1 / (row[i + 1] - row[i]); for (let k = 0; k < D; k++) a[k] *= iv;
    const x = h.subarray(i * D, i * D + D);
    linear(W.proj, a, b); for (let k = 0; k < D; k++) x[k] += b[k];
    layerNorm(W.norm2, x, a); linear(W.mlp0, a, big); for (let k = 0; k < 4 * D; k++) big[k] = gelu(big[k]);
    linear(W.mlp1, big, b); for (let k = 0; k < D; k++) x[k] += b[k];
    layerNorm(W.normOut, x, a);
    for (let k = 0; k < D; k++) pool[comp[i] * D + k] += a[k];
    linear(W.dir0, a, b); for (let k = 0; k < D; k++) b[k] = silu(b[k]);
    linear(W.dir1, b, o3); for (let k = 0; k < 3; k++) dir[i * 3 + k] = Math.tanh(o3[k]);
  }
  for (let c = 0; c < nComp; c++) {
    if (active && !active[c]) continue;
    for (let k = 0; k < D; k++) a[k] = pool[c * D + k] / Math.max(1, size[c]);
    linear(W.sc0, a, b); for (let k = 0; k < D; k++) b[k] = silu(b[k]);
    linear(W.sc1, b, o3); for (let k = 0; k < 3; k++) H.logScale[c * 3 + k] = Math.max(MIN_LOG_SCALE, H.logScale[c * 3 + k] + 2 * Math.tanh(o3[k] / 2) - 1);
  }
  for (let i = 0; i < n * 3; i++) { const c = comp[(i / 3) | 0]; dir[i] *= Math.exp(H.logScale[c * 3 + (i % 3)]); }
  H.grad.set(g); H.update.set(dir);
  return dir;
}
