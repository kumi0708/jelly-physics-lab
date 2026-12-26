import { MAT_BEND } from '../physics/cloth';
import { GROUP_PLATE } from '../physics/types';
import type { World } from '../physics/world';
import { buildGraph, type Graph } from './network';

/**
 * NeDO が最小化する「増分ポテンシャル」(陰的 Euler の 1 ステップを最小化問題として書いたもの) の係数。
 *   E(x) = Σ m|x − x̃|² / 2h² + Σ m g y + 弾性 + 粘性 + ばね + 接触 + 摩擦
 * ネットワークが見るのは E の勾配だけなので、式の中身は学習時と違ってもよい。
 * CPU 版 (cpu.ts) と GPU 版 (nedo.wgsl) が同じ係数を使う。
 */

/** 1/60 秒を何回の陰的ステップに分けるか */
export const NEDO_STEPS = 2;
/** 1 ステップあたりのネットワークの反復回数 */
export const NEDO_ITERS = 8;
/** これ以上硬い固定は、ばねではなく位置の指定 (ピン) として扱う */
export const PIN_K = 1e4;
/** ばねの硬さの上限を k h²/m で表したもの。少ない反復で収束する範囲に抑える */
export const STIFF_CAP = 90;
/** 接触が効き始める距離と、その硬さ (k h²/m) */
export const CONTACT_R = 0.02;
export const CONTACT_K = 24;
/** 摩擦を滑らかにする速さ */
export const SLIP = 0.06;
/** 最初の反復の歩幅と、1 反復で動ける距離の上限 */
export const START_SCALE = 1e-3;
export const MAX_SCALE = 0.02;
/** 布の成分番号 (0, 1 はゼリーと、それにつながるひも) */
export const COMP_CLOTH = 2;
/** ネットワークで解かない粒子 (プレート) */
export const COMP_NONE = 3;
export const N_COMP = 4;

export interface Problem {
  graph: Graph;
  /** 四面体の静止形状の逆行列 (列優先 3×3、サイズ 1 のとき) */
  dmInv: Float32Array;
  /** 物体ごとの [μ, λ, 粘性の時定数] */
  lame: [number, number, number][];
  /** ばねの硬さ。ゼリーの辺は粘性とひずみ硬化だけに使う */
  springK: Float32Array;
}

export function tetInverse(rest: ArrayLike<number>, o: number[], out: Float32Array, at: number): void {
  const [a, b, c, d] = o, e = (p: number, k: number) => rest[p * 3 + k] - rest[a * 3 + k];
  const x1 = e(b, 0), y1 = e(b, 1), z1 = e(b, 2), x2 = e(c, 0), y2 = e(c, 1), z2 = e(c, 2), x3 = e(d, 0), y3 = e(d, 1), z3 = e(d, 2);
  const c1 = [y2 * z3 - z2 * y3, z2 * x3 - x2 * z3, x2 * y3 - y2 * x3], c2 = [y3 * z1 - z3 * y1, z3 * x1 - x3 * z1, x3 * y1 - y3 * x1], c3 = [y1 * z2 - z1 * y2, z1 * x2 - x1 * z2, x1 * y2 - y1 * x2];
  const det = x1 * c1[0] + y1 * c1[1] + z1 * c1[2];
  // 逆行列の行が c1, c2, c3 / det
  for (let k = 0; k < 3; k++) { out[at + k * 3] = c1[k] / det; out[at + k * 3 + 1] = c2[k] / det; out[at + k * 3 + 2] = c3[k] / det; }
}

/** つまみの値から弾性率を決める。XPBD 版と沈み込みがそろうように合わせてある */
export function lameOf(w: World, id: 0 | 1): [number, number, number] {
  const p = w.jelly[id], E = 3.4 * Math.pow(10, (p.hardness / 100) * 2.35);
  const mu = E * (0.6 + 0.9 * Math.pow(p.elasticity / 100, 1.6));
  return [mu, mu * 14, w.mats[id].tau];
}

export function buildProblem(w: World): Problem {
  const pairs: number[] = [];
  for (let e = 0; e < w.edgeL.length; e++) pairs.push(w.edgeIJ[e * 2], w.edgeIJ[e * 2 + 1]);
  // 布は曲げのばねまで含めると隣接が広がりすぎるので、織り目と斜めだけをつなぐ
  const near: number[] = []; for (let e = 0; e < w.edgeL.length; e++) if (w.edgeMat[e] !== MAT_BEND) near.push(pairs[e * 2], pairs[e * 2 + 1]);
  const comp = new Uint32Array(w.n);
  w.bodies.forEach((b, id) => comp.fill(id, b.offset, b.offset + b.count));
  comp.fill(COMP_CLOTH, w.clothOffset, w.ropeOffset);
  for (const r of w.ropes) comp.fill(r.body, r.start, r.start + r.count);
  for (let i = 0; i < w.n; i++) if (w.group[i] === GROUP_PLATE) comp[i] = COMP_NONE;
  const dmInv = new Float32Array(w.tetV0.length * 9);
  for (let t = 0; t < w.tetV0.length; t++) {
    const b = w.bodies[w.tetBody[t]];
    tetInverse(b.topo.rest, [0, 1, 2, 3].map((k) => w.tetIdx[t * 4 + k] - b.offset), dmInv, t * 9);
  }
  const p: Problem = { graph: buildGraph(w.n, near, comp, N_COMP), dmInv, lame: [[0, 0, 0], [0, 0, 0]], springK: new Float32Array(w.edgeL.length) };
  updateProblem(w, p); return p;
}

export function updateProblem(w: World, p: Problem): void {
  p.lame = [lameOf(w, 0), lameOf(w, 1)];
  const ih2 = 1 / (w.h * w.h);
  for (let e = 0; e < p.springK.length; e++) {
    const m = w.mats[w.edgeMat[e]], light = 1 / Math.max(w.w[w.edgeIJ[e * 2]], w.w[w.edgeIJ[e * 2 + 1]]);
    p.springK[e] = Math.min(1 / (m.alpha * w.edgeScale[e]), STIFF_CAP * light * ih2);
  }
}
