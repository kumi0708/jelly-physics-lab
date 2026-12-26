import type { JellyTopology } from './jellyMesh';
import { rotate } from './math';
import { GROUP_CLOTH, GROUP_PLATE } from './types';
import { BOUNDS, G_UNIT, type World } from './world';

/**
 * CPU 版 XPBD ソルバー。
 * 小さなサブステップで各拘束を 1 回ずつ解く "Small Steps" 方式なので、
 * ラグランジュ乗数はサブステップごとに 0 から始まり、保存する必要がない。
 */

export interface Cluster {
  nodes: Int32Array;
  /** 重心からの静止オフセット (塑性変形で変化する) */
  rest: Float32Array;
  rest0: Float32Array;
  mass: Float32Array;
  q: Float32Array;
  weight: number;
}

export function makeClusters(topo: JellyTopology, offset: number): Cluster[] {
  return topo.clusters.map((c, ci) => {
    const n = c.nodes.length;
    const rest = new Float32Array(n * 3), mass = new Float32Array(n);
    let mx = 0, my = 0, mz = 0, M = 0;
    c.nodes.forEach((i, k) => {
      const m = topo.massFrac[i];
      mass[k] = m; M += m;
      mx += topo.rest[i * 3] * m; my += topo.rest[i * 3 + 1] * m; mz += topo.rest[i * 3 + 2] * m;
    });
    c.nodes.forEach((i, k) => {
      rest[k * 3] = topo.rest[i * 3] - mx / M; rest[k * 3 + 1] = topo.rest[i * 3 + 1] - my / M; rest[k * 3 + 2] = topo.rest[i * 3 + 2] - mz / M;
      mass[k] /= M;
    });
    return {
      nodes: Int32Array.from(c.nodes, (i) => i + offset), rest, rest0: rest.slice(), mass,
      q: new Float32Array([0, 0, 0, 1]), weight: ci === topo.clusters.length - 1 ? 0.5 : 1,
    };
  });
}

export function integrate(w: World): void {
  const { x, v, p, h, group } = w;
  const g = -G_UNIT * w.cfg.common.gravity * h;
  const airC = Math.exp(-0.9 * h), airJ = Math.exp(-0.03 * h);
  const [bx, by, bz] = BOUNDS;
  const c0 = w.clothOffset * 3, c1 = w.ropeOffset * 3;
  for (let i = 0, k = 0; k < x.length; i++, k += 3) {
    if (k === c0 && c1 > c0 && !w.clothActive) { i += (c1 - c0) / 3 - 1; k = c1 - 3; continue; }
    const gr = group[i];
    if (gr === GROUP_PLATE) continue;
    const a = gr === GROUP_CLOTH ? airC : airJ;
    v[k] *= a; v[k + 1] = (v[k + 1] + g) * a; v[k + 2] *= a;
    p[k] = x[k]; p[k + 1] = x[k + 1]; p[k + 2] = x[k + 2];
    let X = x[k] + v[k] * h, Y = x[k + 1] + v[k + 1] * h, Z = x[k + 2] + v[k + 2] * h;
    // 実験台の外へ出さない見えない壁
    if (X > bx) X = bx; else if (X < -bx) X = -bx;
    if (Z > bz) Z = bz; else if (Z < -bz) Z = -bz;
    if (Y > by) Y = by;
    x[k] = X; x[k + 1] = Y; x[k + 2] = Z;
  }
  for (const f of w.frames) if (f.dyn >= 0) {
    const k = f.dyn * 3;
    v[k + 1] = (v[k + 1] + f.acc * h) * Math.exp(-f.drag * h);
    p[k] = f.ppos[0]; p[k + 1] = x[k + 1]; p[k + 2] = f.ppos[2];
    f.ppos[1] = x[k + 1];
    x[k] = f.pos[0]; x[k + 2] = f.pos[2];
    x[k + 1] = Math.min(f.yMax, Math.max(f.yMin, x[k + 1] + v[k + 1] * h));
    f.pos[1] = x[k + 1];
  }
}

const o3 = [0, 0, 0];

export function solveAttachments(w: World): void {
  const { attP, attF, attL, attK, frames, x, p, w: im, h } = w;
  const ih2 = 1 / (h * h), gam = 0.004 / h;
  for (let a = 0; a < w.attCount; a++) {
    const i = attP[a];
    if (i < 0) continue;
    const f = frames[attF[a]];
    if (!f.attachOn) continue;
    rotate(f.quat, attL[a * 3], attL[a * 3 + 1], attL[a * 3 + 2], o3);
    const k = i * 3;
    let dx = o3[0] + f.pos[0] - x[k], dy = o3[1] + f.pos[1] - x[k + 1], dz = o3[2] + f.pos[2] - x[k + 2];
    const len = Math.hypot(dx, dy, dz);
    if (len > 0.6) { const s = 0.6 / len; dx *= s; dy *= s; dz *= s; }
    const wi = im[i], at = ih2 / attK[a];
    if (f.dyn >= 0) {
      // 横方向は枠に固定、縦方向はプレートと質量比で分け合う
      const wp = im[f.dyn], s = wi / (wi + at);
      x[k] += dx * s; x[k + 2] += dz * s;
      const l = dy / (wi + wp + at);
      x[k + 1] += wi * l; x[f.dyn * 3 + 1] -= wp * l; f.pos[1] = x[f.dyn * 3 + 1];
    } else {
      const s = wi / ((1 + gam) * wi + at);
      x[k] += (dx - gam * (x[k] - p[k] - f.pos[0] + f.ppos[0])) * s;
      x[k + 1] += (dy - gam * (x[k + 1] - p[k + 1] - f.pos[1] + f.ppos[1])) * s;
      x[k + 2] += (dz - gam * (x[k + 2] - p[k + 2] - f.pos[2] + f.ppos[2])) * s;
    }
  }
}

/** Distance Constraint。Kelvin–Voigt 型の粘性と、降伏後の塑性流動を含む */
export function solveEdges(w: World, from: number, to: number): void {
  const { x, p, w: im, edgeIJ, edgeL, edgeL0, edgeMat, edgeScale, mats, h } = w;
  const ih2 = 1 / (h * h);
  const al = mats.map((m) => m.alpha * ih2), ga = mats.map((m) => m.tau / h), sc = mats.map((m) => m.scale);
  const pr = mats.map((m) => m.plasticRate * h), yi = mats.map((m) => m.yield);
  for (let e = from; e < to; e++) {
    const a = edgeIJ[e * 2], b = edgeIJ[e * 2 + 1], A = a * 3, B = b * 3;
    const m = edgeMat[e], wa = im[a], wb = im[b];
    const dx = x[A] - x[B], dy = x[A + 1] - x[B + 1], dz = x[A + 2] - x[B + 2];
    const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (len < 1e-7) continue;
    const il = 1 / len, nx = dx * il, ny = dy * il, nz = dz * il;
    const rl = edgeL[e] * sc[m], C = len - rl;
    const rel = nx * (dx - p[A] + p[B]) + ny * (dy - p[A + 1] + p[B + 1]) + nz * (dz - p[A + 2] + p[B + 2]);
    const g = ga[m];
    // 伸びるほど硬くなるゲルのひずみ硬化
    const st = C > 0 && m < 2 ? C / rl : 0;
    const l = -(C + g * rel) / ((1 + g) * (wa + wb) + (al[m] * edgeScale[e]) / (1 + 9 * st * st));
    x[A] += nx * l * wa; x[A + 1] += ny * l * wa; x[A + 2] += nz * l * wa;
    x[B] -= nx * l * wb; x[B + 1] -= ny * l * wb; x[B + 2] -= nz * l * wb;
    if (pr[m] > 0) {
      const over = Math.abs(C) - yi[m] * rl;
      if (over > 0) {
        const L0 = edgeL0[e];
        const nl = edgeL[e] + (Math.sign(C) * over / sc[m]) * pr[m];
        edgeL[e] = nl < L0 * 0.45 ? L0 * 0.45 : nl > L0 * 2.2 ? L0 * 2.2 : nl;
      }
    }
  }
}

/** Volume Constraint。C = V − V₀ を四面体ごとに解く */
export function solveTets(w: World): void {
  const { x, w: im, tetIdx, tetV0, tetBody, bodies, h } = w;
  const ih2 = 1 / (h * h);
  const s0 = bodies[0].size ** 3, s1 = bodies[1].size ** 3;
  const a0 = bodies[0].bulkInv * ih2, a1 = bodies[1].bulkInv * ih2;
  for (let t = 0, q = 0; t < tetV0.length; t++, q += 4) {
    const i0 = tetIdx[q], i1 = tetIdx[q + 1], i2 = tetIdx[q + 2], i3 = tetIdx[q + 3];
    const a = i0 * 3, b = i1 * 3, c = i2 * 3, d = i3 * 3;
    const ax = x[a], ay = x[a + 1], az = x[a + 2];
    const x1 = x[b] - ax, y1 = x[b + 1] - ay, z1 = x[b + 2] - az;
    const x2 = x[c] - ax, y2 = x[c + 1] - ay, z2 = x[c + 2] - az;
    const x3 = x[d] - ax, y3 = x[d + 1] - ay, z3 = x[d + 2] - az;
    // ∇_i V × 6
    const g1x = y2 * z3 - z2 * y3, g1y = z2 * x3 - x2 * z3, g1z = x2 * y3 - y2 * x3;
    const g2x = y3 * z1 - z3 * y1, g2y = z3 * x1 - x3 * z1, g2z = x3 * y1 - y3 * x1;
    const g3x = y1 * z2 - z1 * y2, g3y = z1 * x2 - x1 * z2, g3z = x1 * y2 - y1 * x2;
    const g0x = -g1x - g2x - g3x, g0y = -g1y - g2y - g3y, g0z = -g1z - g2z - g3z;
    const V0 = tetV0[t] * (tetBody[t] ? s1 : s0);
    const C6 = g3x * x3 + g3y * y3 + g3z * z3 - 6 * V0;
    const w0 = im[i0], w1 = im[i1], w2 = im[i2], w3 = im[i3];
    const den = w0 * (g0x * g0x + g0y * g0y + g0z * g0z) + w1 * (g1x * g1x + g1y * g1y + g1z * g1z)
      + w2 * (g2x * g2x + g2y * g2y + g2z * g2z) + w3 * (g3x * g3x + g3y * g3y + g3z * g3z)
      + 36 * V0 * (tetBody[t] ? a1 : a0);
    if (den < 1e-20) continue;
    const l = -C6 / den;
    x[a] += g0x * l * w0; x[a + 1] += g0y * l * w0; x[a + 2] += g0z * l * w0;
    x[b] += g1x * l * w1; x[b + 1] += g1y * l * w1; x[b + 2] += g1z * l * w1;
    x[c] += g2x * l * w2; x[c + 1] += g2y * l * w2; x[c + 2] += g2z * l * w2;
    x[d] += g3x * l * w3; x[d + 1] += g3y * l * w3; x[d + 2] += g3z * l * w3;
  }
}

/**
 * Shape Matching。領域クラスタごとに最適回転を求め、静止形状へ戻す目標位置を作る。
 * 複数クラスタの目標は加重平均し、コンプライアンス付きの距離 0 拘束として解く。
 */
export function solveShapes(w: World): void {
  const { x, w: im, goal, goalW, h, mats } = w;
  const ih2 = 1 / (h * h);
  w.bodies.forEach((body, id) => {
    const s = body.size, from = body.offset, to = from + body.count;
    goal.fill(0, from * 3, to * 3); goalW.fill(0, from, to);
    const rate = mats[id].plasticRate * h, yld = mats[id].yield * 0.35;
    for (const c of body.clusters) {
      const { nodes, rest, mass, q } = c, m = nodes.length;
      let cx = 0, cy = 0, cz = 0;
      for (let k = 0; k < m; k++) { const i = nodes[k] * 3, mk = mass[k]; cx += x[i] * mk; cy += x[i + 1] * mk; cz += x[i + 2] * mk; }
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0, a8 = 0;
      for (let k = 0; k < m; k++) {
        const i = nodes[k] * 3, mk = mass[k];
        const px = (x[i] - cx) * mk, py = (x[i + 1] - cy) * mk, pz = (x[i + 2] - cz) * mk;
        const rx = rest[k * 3], ry = rest[k * 3 + 1], rz = rest[k * 3 + 2];
        a0 += px * rx; a1 += py * rx; a2 += pz * rx;
        a3 += px * ry; a4 += py * ry; a5 += pz * ry;
        a6 += px * rz; a7 += py * rz; a8 += pz * rz;
      }
      extractRotation(q, a0, a1, a2, a3, a4, a5, a6, a7, a8, 3);
      const [qx, qy, qz, qw] = q;
      const r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qz * qw), r02 = 2 * (qx * qz + qy * qw);
      const r10 = 2 * (qx * qy + qz * qw), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qx * qw);
      const r20 = 2 * (qx * qz - qy * qw), r21 = 2 * (qy * qz + qx * qw), r22 = 1 - 2 * (qx * qx + qy * qy);
      const cw = c.weight;
      let dev = 0, size = 0;
      for (let k = 0; k < m; k++) {
        const n = nodes[k], i = n * 3;
        const rx = rest[k * 3] * s, ry = rest[k * 3 + 1] * s, rz = rest[k * 3 + 2] * s;
        const gx = cx + r00 * rx + r01 * ry + r02 * rz, gy = cy + r10 * rx + r11 * ry + r12 * rz, gz = cz + r20 * rx + r21 * ry + r22 * rz;
        goal[i] += gx * cw; goal[i + 1] += gy * cw; goal[i + 2] += gz * cw; goalW[n] += cw;
        if (rate > 0) { dev += Math.abs(x[i] - gx) + Math.abs(x[i + 1] - gy) + Math.abs(x[i + 2] - gz); size += Math.abs(rx) + Math.abs(ry) + Math.abs(rz); }
      }
      if (rate > 0 && dev > yld * size) {
        // 塑性流動: 静止形状そのものを現在の形へ近づける
        const f = Math.min(1, rate * (1 - (yld * size) / dev));
        for (let k = 0; k < m; k++) {
          const i = nodes[k] * 3, dx = (x[i] - cx) / s, dy = (x[i + 1] - cy) / s, dz = (x[i + 2] - cz) / s;
          rest[k * 3] += f * (r00 * dx + r10 * dy + r20 * dz - rest[k * 3]);
          rest[k * 3 + 1] += f * (r01 * dx + r11 * dy + r21 * dz - rest[k * 3 + 1]);
          rest[k * 3 + 2] += f * (r02 * dx + r12 * dy + r22 * dz - rest[k * 3 + 2]);
        }
      }
    }
    const at = body.smAlpha * ih2;
    for (let i = from; i < to; i++) {
      const gw = goalW[i];
      if (gw === 0) continue;
      const k = i * 3, f = im[i] / (im[i] + at);
      x[k] += (goal[k] / gw - x[k]) * f; x[k + 1] += (goal[k + 1] / gw - x[k + 1]) * f; x[k + 2] += (goal[k + 2] / gw - x[k + 2]) * f;
    }
  });
}

/** Müller らの反復法で A = R S の回転 R を四元数として取り出す (前回値から開始) */
export function extractRotation(
  q: Float32Array, a0: number, a1: number, a2: number, a3: number, a4: number, a5: number, a6: number, a7: number, a8: number, iters: number,
): void {
  let qx = q[0], qy = q[1], qz = q[2], qw = q[3];
  for (let it = 0; it < iters; it++) {
    const r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qz * qw), r02 = 2 * (qx * qz + qy * qw);
    const r10 = 2 * (qx * qy + qz * qw), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qx * qw);
    const r20 = 2 * (qx * qz - qy * qw), r21 = 2 * (qy * qz + qx * qw), r22 = 1 - 2 * (qx * qx + qy * qy);
    let ox = r10 * a2 - r20 * a1 + r11 * a5 - r21 * a4 + r12 * a8 - r22 * a7;
    let oy = r20 * a0 - r00 * a2 + r21 * a3 - r01 * a5 + r22 * a6 - r02 * a8;
    let oz = r00 * a1 - r10 * a0 + r01 * a4 - r11 * a3 + r02 * a7 - r12 * a6;
    const d = 1 / (Math.abs(r00 * a0 + r10 * a1 + r20 * a2 + r01 * a3 + r11 * a4 + r21 * a5 + r02 * a6 + r12 * a7 + r22 * a8) + 1e-9);
    ox *= d; oy *= d; oz *= d;
    const ang = Math.sqrt(ox * ox + oy * oy + oz * oz);
    if (ang < 1e-7) break;
    const s = Math.sin(ang / 2) / ang, c = Math.cos(ang / 2);
    ox *= s; oy *= s; oz *= s;
    const nx = c * qx + ox * qw + oy * qz - oz * qy;
    const ny = c * qy + oy * qw + oz * qx - ox * qz;
    const nz = c * qz + oz * qw + ox * qy - oy * qx;
    const nw = c * qw - ox * qx - oy * qy - oz * qz;
    const l = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz + nw * nw);
    qx = nx * l; qy = ny * l; qz = nz * l; qw = nw * l;
  }
  if (Number.isFinite(qx + qy + qz + qw)) { q[0] = qx; q[1] = qy; q[2] = qz; q[3] = qw; } else { q[0] = q[1] = q[2] = 0; q[3] = 1; }
}

export const V_MAX = 16;

/** 位置の差から速度を求める */
export function finish(w: World): void {
  const { x, v, p, h } = w;
  const ih = 1 / h;
  const c1 = w.ropeOffset, c0 = w.clothActive || c1 === w.clothOffset ? -1 : w.clothOffset;
  for (let i = 0; i < w.n; i++) {
    if (i === c0) { i = c1 - 1; continue; }
    const k = i * 3;
    let vx = (x[k] - p[k]) * ih, vy = (x[k + 1] - p[k + 1]) * ih, vz = (x[k + 2] - p[k + 2]) * ih;
    const s2 = vx * vx + vy * vy + vz * vz;
    if (s2 > V_MAX * V_MAX) { const s = V_MAX / Math.sqrt(s2); vx *= s; vy *= s; vz *= s; }
    v[k] = vx; v[k + 1] = vy; v[k + 2] = vz;
  }
}

/** 重心に対する Newton の衝突則の状態。接触の始まりに進入速度を記録し、離れる瞬間に離脱速度を決める */
export interface Bounce { on: boolean; vin: number; t: number; n: [number, number, number] }

/** この速さより遅い接触は衝突とみなさない */
const IMPACT_MIN = 1.1;

/**
 * 物体単位の処理。
 * 1. 剛体運動を除いた成分だけを減衰させる (Müller 2007)。落下や滑りの速さは変えず、揺れだけが静まる。
 * 2. 反発係数 e に従い、離れる瞬間の重心速度を e·v_in に合わせる。
 */
export function bodyPass(w: World, dt: number): void {
  const { x, v } = w;
  const U: number[][] = [];
  for (const b of w.bodies) {
    const m = b.topo.massFrac;
    let cx = 0, cy = 0, cz = 0, ux = 0, uy = 0, uz = 0;
    for (let i = 0; i < b.count; i++) {
      const k = (b.offset + i) * 3, mi = m[i];
      cx += x[k] * mi; cy += x[k + 1] * mi; cz += x[k + 2] * mi; ux += v[k] * mi; uy += v[k + 1] * mi; uz += v[k + 2] * mi;
    }
    U.push([ux, uy, uz]);
    const f = 1 - Math.exp(-b.rigidDamp * dt);
    if (f < 1e-5) continue;
    let lx = 0, ly = 0, lz = 0, xx = 0, yy = 0, zz = 0, xy = 0, yz = 0, zx = 0;
    for (let i = 0; i < b.count; i++) {
      const k = (b.offset + i) * 3, mi = m[i];
      const rx = x[k] - cx, ry = x[k + 1] - cy, rz = x[k + 2] - cz, vx = v[k] - ux, vy = v[k + 1] - uy, vz = v[k + 2] - uz;
      lx += mi * (ry * vz - rz * vy); ly += mi * (rz * vx - rx * vz); lz += mi * (rx * vy - ry * vx);
      xx += mi * rx * rx; yy += mi * ry * ry; zz += mi * rz * rz; xy += mi * rx * ry; yz += mi * ry * rz; zx += mi * rz * rx;
    }
    const [ox, oy, oz] = solveSym(yy + zz, zz + xx, xx + yy, -xy, -yz, -zx, lx, ly, lz);
    for (let i = 0; i < b.count; i++) {
      const k = (b.offset + i) * 3;
      const rx = x[k] - cx, ry = x[k + 1] - cy, rz = x[k + 2] - cz;
      v[k] += (ux + oy * rz - oz * ry - v[k]) * f;
      v[k + 1] += (uy + oz * rx - ox * rz - v[k + 1]) * f;
      v[k + 2] += (uz + ox * ry - oy * rx - v[k + 2]) * f;
    }
  }
  for (const [id, dv] of restitution(w, U)) {
    const b = w.bodies[id];
    for (let k = b.offset * 3; k < (b.offset + b.count) * 3; k += 3) { v[k] += dv[0]; v[k + 1] += dv[1]; v[k + 2] += dv[2]; }
  }
}

/** 接触法線の合計と重心速度から、各物体へ一様に足す速度を求める (GPU 版も同じ関数を使う) */
export function restitution(w: World, U: number[][]): [number, number[]][] {
  const { push } = w.contacts, out: [number, number[]][] = [];
  const e = w.jelly.map((j) => j.restitution), mA = w.jelly[0].mass, mB = w.jelly[1].mass;
  for (let s = 0; s < 3; s++) {
    const o = s * 4, st = w.bounce[s], last = w.lastU;
    const u = s < 2 ? U[s] : [U[0][0] - U[1][0], U[0][1] - U[1][1], U[0][2] - U[1][2]];
    const l = s < 2 ? last[s] : [last[0][0] - last[1][0], last[0][1] - last[1][1], last[0][2] - last[1][2]];
    if (push[o + 3] > 0) {
      const len = Math.hypot(push[o], push[o + 1], push[o + 2]);
      if (!st.on && len > 1e-6) {
        st.n = [push[o] / len, push[o + 1] / len, push[o + 2] / len];
        st.vin = -(l[0] * st.n[0] + l[1] * st.n[1] + l[2] * st.n[2]); st.t = w.t; st.on = true;
      }
    } else if (st.on) {
      st.on = false;
      const vout = u[0] * st.n[0] + u[1] * st.n[1] + u[2] * st.n[2];
      if (st.vin > IMPACT_MIN && vout > 0.05 && w.t - st.t < 0.7) {
        const d = (s < 2 ? e[s] : Math.sqrt(e[0] * e[1])) * st.vin - vout;
        const add = (id: number, k: number) => { const dv = st.n.map((c) => c * d * k); out.push([id, dv]); for (let c = 0; c < 3; c++) U[id][c] += dv[c]; };
        if (s < 2) add(s, 1); else { add(0, mB / (mA + mB)); add(1, -mA / (mA + mB)); }
      }
    }
  }
  push.fill(0);
  w.lastU = U;
  return out;
}

/** 対称 3×3 連立方程式 (慣性テンソル) を余因子で解く */
export function solveSym(a: number, b: number, c: number, d: number, e: number, f: number, x: number, y: number, z: number): [number, number, number] {
  // | a d f |
  // | d b e |
  // | f e c |
  const A = b * c - e * e, B = f * e - d * c, C = d * e - b * f;
  const det = a * A + d * B + f * C;
  if (Math.abs(det) < 1e-12) return [0, 0, 0];
  const i = 1 / det;
  return [
    (A * x + B * y + C * z) * i,
    (B * x + (a * c - f * f) * y + (d * f - a * e) * z) * i,
    (C * x + (d * f - a * e) * y + (a * b - d * d) * z) * i,
  ];
}

/** 変形後の表面三角形から外向き法線を作り直す */
export function updateNormals(w: World): void {
  const { x, normals: N } = w;
  for (const b of w.bodies) {
    N.fill(0, b.offset * 3, (b.offset + b.count) * 3);
    const T = b.surfTris;
    for (let t = 0; t < T.length; t += 3) {
      const a = T[t] * 3, c = T[t + 1] * 3, d = T[t + 2] * 3;
      const ux = x[c] - x[a], uy = x[c + 1] - x[a + 1], uz = x[c + 2] - x[a + 2];
      const vx = x[d] - x[a], vy = x[d + 1] - x[a + 1], vz = x[d + 2] - x[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      for (const k of [a, c, d]) { N[k] += nx; N[k + 1] += ny; N[k + 2] += nz; }
    }
    for (const i of b.surface) {
      const k = i * 3, l = Math.sqrt(N[k] * N[k] + N[k + 1] * N[k + 1] + N[k + 2] * N[k + 2]);
      if (l > 1e-12) { N[k] /= l; N[k + 1] /= l; N[k + 2] /= l; } else N[k + 1] = 1;
    }
  }
}
