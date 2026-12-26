import { CLOTH_GRIP, JELLY_GRIP, K, sdf } from '../physics/contacts';
import { SKIN } from '../physics/jellyMesh';
import { rotate, rotateInv } from '../physics/math';
import * as S from '../physics/solver';
import { GROUP_CLOTH, GROUP_PLATE } from '../physics/types';
import { BOUNDS, G_UNIT, frameToWorld, type World } from '../physics/world';
import { forward, newHistory, type History, type Weights } from './network';
import { buildProblem, COMP_CLOTH, CONTACT_K, CONTACT_R, MAX_SCALE, NEDO_ITERS, N_COMP, PIN_K, SLIP, START_SCALE, updateProblem, type Problem } from './problem';

/** 四面体 1 個の Stable Neo-Hookean (Smith 2018) の勾配を g に足す。公式の nedo/energy/tet.py と同じ式 */
export function tetGradient(x: ArrayLike<number>, i: ArrayLike<number>, at: number, D: ArrayLike<number>, d: number, vol: number, inv: number, mu: number, lam: number, g: Float32Array | Float64Array): number {
  const a = i[at] * 3, F = new Array(9).fill(0);
  for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) { const e = x[i[at + 1 + k] * 3 + c] - x[a + c]; for (let r = 0; r < 3; r++) F[r * 3 + c] += e * D[d + r * 3 + k] * inv; }
  const f0 = F.slice(0, 3), f1 = F.slice(3, 6), f2 = F.slice(6, 9), c0 = cross(f1, f2), c1 = cross(f2, f0), c2 = cross(f0, f1);
  const J = f0[0] * c0[0] + f0[1] * c0[1] + f0[2] * c0[2], st = J - 1 - mu / lam, p = lam * st, P = [f0.map((v, c) => mu * v + p * c0[c]), f1.map((v, c) => mu * v + p * c1[c]), f2.map((v, c) => mu * v + p * c2[c])];
  for (let k = 0; k < 3; k++) { const j = i[at + 1 + k] * 3; for (let c = 0; c < 3; c++) { let h = 0; for (let r = 0; r < 3; r++) h += P[r][c] * D[d + r * 3 + k]; h *= vol * inv; g[j + c] += h; g[a + c] -= h; } }
  return vol * (0.5 * mu * (F.reduce((s, v) => s + v * v, 0) - 3) + 0.5 * lam * st * st - (0.5 * mu * mu) / lam);
}
const cross = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/** 公式の friction_work の勾配の大きさ。tl は接線方向のずれ */
const slipForce = (load: number, tl: number, eps: number) => { const r = Math.min(tl / eps, 1); return load * r * (2 - r); };

/**
 * NeDO を CPU で動かす参照実装。GPU 版の照合とテストに使う (実時間では動かない)。
 */
export class NedoCpu {
  readonly prob: Problem;
  readonly hist: History;
  iters = NEDO_ITERS;
  /** 反復ごとの勾配の大きさ (収束の確認用) */
  residual: number[] = [];
  private pin: Uint8Array;
  private inertial: Float32Array;
  private vPrev: Float32Array;
  private seen = -1;

  constructor(readonly w: World, private W: Weights) {
    this.prob = buildProblem(w); this.hist = newHistory(w.n, N_COMP, START_SCALE);
    this.pin = new Uint8Array(w.n); this.inertial = new Float32Array(w.n * 3); this.vPrev = w.v.slice();
    // 最初のステップは自由落下とみなして始める
    for (let i = 0; i < w.n; i++) this.vPrev[i * 3 + 1] += G_UNIT * w.common.gravity * w.h;
  }

  step(n: number): void { for (let s = 0; s < n; s++) this.one(); this.w.guard(); }

  private prepare(): ReturnType<World['contacts']['planes']> {
    const { w, pin } = this, { x, v, p, h } = w, g = G_UNIT * w.common.gravity, [bx, by, bz] = BOUNDS;
    pin.fill(0); p.set(x);
    for (let i = 0; i < w.n; i++) {
      const k = i * 3, gr = w.group[i]; if (gr === GROUP_PLATE) { pin[i] = 1; continue; }
      const a = Math.exp(-(gr === GROUP_CLOTH ? 0.9 : 0.03) * h);
      for (let c = 0; c < 3; c++) this.inertial[k + c] = x[k + c] + v[k + c] * a * h;
      // 自由落下しているときだけ重力ぶん先へ進めて始める (公式の initialization: adaptive)
      const dy = Math.min(Math.max((this.vPrev[k + 1] - v[k + 1]) * h, 0), g * h * h);
      x[k] = clamp(this.inertial[k], bx); x[k + 1] = Math.min(this.inertial[k + 1] - dy, by); x[k + 2] = clamp(this.inertial[k + 2], bz);
    }
    for (const f of w.frames) if (f.dyn >= 0) {
      const k = f.dyn * 3; v[k + 1] = (v[k + 1] + f.acc * h) * Math.exp(-f.drag * h);
      f.ppos[1] = x[k + 1]; x[k] = f.pos[0]; x[k + 2] = f.pos[2]; this.inertial[k + 1] = x[k + 1] + v[k + 1] * h; x[k + 1] = Math.min(f.yMax, Math.max(f.yMin, this.inertial[k + 1])); f.pos[1] = x[k + 1];
    }
    const o = [0, 0, 0]; this.held = [];
    for (let a = 0; a < w.attCount; a++) {
      const i = w.attP[a], f = w.frames[w.attF[a]]; if (i < 0 || !f.attachOn || w.attK[a] < PIN_K) continue;
      pin[i] = 1; if (f.dyn >= 0) this.held.push([i, f.dyn]); frameToWorld(f, w.attL[a * 3], w.attL[a * 3 + 1], w.attL[a * 3 + 2], o); x.set(o, i * 3);
    }
    S.updateNormals(w); w.contacts.broadphase();
    return w.contacts.planes();
  }

  /** 増分ポテンシャルの勾配。プレート (y だけ動く) の対角成分も返す */
  gradient(planes: ReturnType<World['contacts']['planes']>, g: Float32Array): void {
    const { w, prob } = this, { x, p, h, w: im } = w, ih2 = 1 / (h * h), eps = SLIP * h, on = (i: number) => w.clothActive || i < w.clothOffset || i >= w.ropeOffset;
    g.fill(0); const plate = this.plate; plate.clear(); for (const f of w.frames) if (f.dyn >= 0) plate.set(f.dyn, [(ih2 / im[f.dyn]) * (x[f.dyn * 3 + 1] - this.inertial[f.dyn * 3 + 1]), ih2 / im[f.dyn]]);
    for (let t = 0; t < w.tetV0.length; t++) { const b = w.tetBody[t], s = w.bodies[b].size, [mu, lam] = prob.lame[b]; tetGradient(x, w.tetIdx, t * 4, prob.dmInv, t * 9, w.tetV0[t] * s ** 3, 1 / s, mu, lam, g); }
    for (let e = 0; e < w.edgeL.length; e++) {
      const i = w.edgeIJ[e * 2], j = w.edgeIJ[e * 2 + 1], a = i * 3, b = j * 3, m = w.edgeMat[e]; if (!on(i)) continue;
      const d = [0, 1, 2].map((c) => x[a + c] - x[b + c]), l = Math.hypot(d[0], d[1], d[2]) + 1e-12;
      let rel = 0; for (let c = 0; c < 3; c++) rel += (d[c] / l) * (d[c] - p[a + c] + p[b + c]);
      const k = prob.springK[e], rl = w.edgeL0[e] * w.mats[m].scale, st = Math.min(1.2, Math.max(-1, l / rl - 1));
      const C = m >= 2 ? l - rl : w.mats[m].plasticRate > 0 ? 0 : 9 * st ** 3 * rl, f = k * (C + (w.mats[m].tau / h) * rel);
      for (let c = 0; c < 3; c++) { g[a + c] += (f * d[c]) / l; g[b + c] -= (f * d[c]) / l; }
    }
    const { ids, val } = planes, st = K + 2, sv = K + 4;
    for (let q = 0; q < planes.n; q++) {
      const i = ids[q * st], body = ids[q * st + 1], o = q * sv, n = [val[o], val[o + 1], val[o + 2]], r = [x[i * 3], x[i * 3 + 1], x[i * 3 + 2]], u = r.map((v, c) => v - p[i * 3 + c]);
      for (let k = 0; k < K; k++) { const j = ids[q * st + 2 + k] * 3, b = val[o + 4 + k]; for (let c = 0; c < 3; c++) { r[c] -= b * x[j + c]; u[c] -= b * (x[j + c] - p[j + c]); } }
      const pen = CONTACT_R - (n[0] * r[0] + n[1] * r[1] + n[2] * r[2] + val[o + 3]); if (pen <= 0) continue;
      const cloth = i >= w.clothOffset, load = ((Math.min(CONTACT_K, 1e9) * ih2) / im[i]) * (pen / CONTACT_R) * Math.min(pen, 0.05) * (cloth ? 1 : 0.5);
      const un = u[0] * n[0] + u[1] * n[1] + u[2] * n[2], t = u.map((v, c) => v - un * n[c]), tl = Math.hypot(t[0], t[1], t[2]) + 1e-12;
      const mu = cloth ? CLOTH_GRIP * Math.sqrt(w.common.clothFriction * w.jelly[body].friction) : Math.sqrt(w.jelly[0].friction * w.jelly[1].friction), fr = slipForce(mu * load, tl, eps);
      for (let c = 0; c < 3; c++) { const f = -load * n[c] + (fr * t[c]) / tl; g[i * 3 + c] += f; for (let k = 0; k < K; k++) g[ids[q * st + 2 + k] * 3 + c] -= f * val[o + 4 + k]; }
    }
    const tgt = [0, 0, 0], out = [0, 0, 0, 0], loc = [0, 0, 0], pw = [0, 0, 0];
    for (let a = 0; a < w.attCount; a++) {
      const i = w.attP[a], f = w.frames[w.attF[a]]; if (i < 0 || !f.attachOn || this.pin[i] || !on(i)) continue;
      frameToWorld(f, w.attL[a * 3], w.attL[a * 3 + 1], w.attL[a * 3 + 2], tgt);
      const k = Math.min(w.attK[a], (30 * ih2) / im[i]); for (let c = 0; c < 3; c++) g[i * 3 + c] += k * (x[i * 3 + c] - tgt[c]);
    }
    for (let i = 0; i < w.n; i++) {
      const gr = w.group[i], k = i * 3; if (gr === GROUP_PLATE || !on(i)) continue;
      const m = 1 / im[i]; for (let c = 0; c < 3; c++) g[k + c] += m * ih2 * (x[k + c] - this.inertial[k + c]); g[k + 1] += m * G_UNIT * w.common.gravity;
      for (const f of w.frames) {
        if (!f.collide || !(f.mask & (1 << gr))) continue;
        const rad = gr < 2 ? SKIN : gr === GROUP_CLOTH ? w.cloth!.thickness + 0.004 : 0.02, pen = CONTACT_R - (sdf(f, x[k], x[k + 1], x[k + 2], out) - rad); if (pen <= 0) continue;
        const load = CONTACT_K * ih2 * m * (pen / CONTACT_R) * Math.min(pen, 0.05), n = out;
        rotateInv(f.quat, x[k] - f.pos[0], x[k + 1] - f.pos[1], x[k + 2] - f.pos[2], loc); rotate(f.pquat, loc[0], loc[1], loc[2], pw);
        const u = [0, 1, 2].map((c) => pw[c] + f.ppos[c] - p[k + c]), un = u[0] * n[0] + u[1] * n[1] + u[2] * n[2], t = u.map((v, c) => v - un * n[c]), tl = Math.hypot(t[0], t[1], t[2]) + 1e-12;
        const fr = slipForce((gr < 2 ? JELLY_GRIP * w.jelly[gr].friction : w.common.clothFriction) * f.friction * load, tl, eps);
        for (let c = 0; c < 3; c++) g[k + c] += -load * n[c] + (fr * t[c]) / tl;
        if (f.dyn >= 0) { const q = plate.get(f.dyn)!; q[0] += load * n[1]; q[1] += (2 * load) / pen; }
      }
    }
    // プレートに固定した節点が受ける力は、そのままプレートへ伝わる
    for (const [i, k] of this.held) { const q = plate.get(k)!, b = w.group[i]; q[0] += g[i * 3 + 1]; q[1] += ih2 / im[i] + 8 * prob.lame[b][0] * w.bodies[b].topo.spacing * w.bodies[b].size; }
  }
  /** プレート粒子 → [勾配, 2 階微分]。高さだけの 1 変数なので Newton 法で直接解く */
  private plate = new Map<number, [number, number]>();
  /** プレートに固定した節点 [節点, プレート粒子] */
  private held: [number, number][] = [];
  private movePlates(): void {
    const { x, frames } = this.w;
    for (const f of frames) if (f.dyn >= 0) {
      const [a, b] = this.plate.get(f.dyn)!, y = Math.min(f.yMax, Math.max(f.yMin, x[f.dyn * 3 + 1] - clamp(a / b, MAX_SCALE))), d = y - x[f.dyn * 3 + 1];
      x[f.dyn * 3 + 1] = f.pos[1] = y; for (const [i, k] of this.held) if (k === f.dyn) x[i * 3 + 1] += d;
    }
  }

  private one(): void {
    const { w } = this, { x, v, h } = w;
    if (this.seen !== w.rev.mats) { this.seen = w.rev.mats; updateProblem(w, this.prob); }
    w.contacts.beginBatch(); w.advanceFrames();
    const planes = this.prepare(), g = new Float32Array(w.n * 3), active = Uint8Array.of(0, 0, 0, 0);
    // 全部の節点が固定されている物体は、固定が外れるまで履歴を動かさない
    for (let i = 0; i < w.n; i++) if (!this.pin[i] && (w.clothActive || w.group[i] !== GROUP_CLOTH)) active[this.prob.graph.comp[i]] = 1;
    this.residual = [];
    const measure = () => { let s = 0; for (let i = 0; i < w.n; i++) if (!this.pin[i] && (w.clothActive || w.group[i] !== GROUP_CLOTH)) s += (g[i * 3] ** 2 + g[i * 3 + 1] ** 2 + g[i * 3 + 2] ** 2) * w.w[i] ** 2; this.residual.push(Math.sqrt(s / w.n) * h * h); };
    for (let it = 0; it < this.iters; it++) {
      this.gradient(planes, g); measure();
      const d = forward(this.W, this.prob.graph, g, this.pin, this.hist, active), cap = Math.log(MAX_SCALE);
      for (let c = 0; c < N_COMP * 3; c++) this.hist.logScale[c] = Math.min(this.hist.logScale[c], cap);
      for (let i = 0; i < w.n; i++) if (!this.pin[i] && (active[COMP_CLOTH] || w.group[i] !== GROUP_CLOTH)) for (let c = 0; c < 3; c++) x[i * 3 + c] += d[i * 3 + c];
      this.movePlates();
    }
    this.gradient(planes, g); measure();
    w.contacts.project();
    this.vPrev.set(v); for (let i = 0; i < w.n; i++) if (this.pin[i]) this.vPrev[i * 3 + 1] += G_UNIT * w.common.gravity * h;
    S.finish(w); w.t += h; w.sub++;
    S.bodyPass(w, h);
  }
}
const clamp = (v: number, b: number) => Math.min(b, Math.max(-b, v));
