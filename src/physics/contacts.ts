import { SpatialHash } from './hash';
import { SKIN, type JellyTopology } from './jellyMesh';
import { rotate, rotateInv } from './math';
import type { Frame, World } from './world';

/**
 * 接触の検出と解決。
 *
 * ゼリーの表面は「法線付きの点群 (surfel)」として扱い、近傍 surfel の重み付き平均から
 * 滑らかな陰関数面を作る。点 x と面の拘束は
 *   C = ½[ n̄·(x − p̄) + Σ b_k n_k·(x − x_k) ] − h ≥ 0
 * で、補正を質量比で x と surfel の両方へ配る。布がゼリーに押し返されるのと同じ力積で
 * ゼリーも布から押されるため、双方向の接触になる。
 */

/** 接触面を作る surfel の数 */
export const K = 12;
const MARGIN = 0.07;
/** 布とゼリーの間の付着を表す摩擦の倍率 */
export const CLOTH_GRIP = 9;
/** ゼリーと台や治具の間の倍率。湿ったゼリーは皿に吸い付くので、乾いた固体どうしより滑りにくい */
export const JELLY_GRIP = 3;

/** 接触数の添字 */
export const HIT = { AB: 0, A_SOLID: 1, B_SOLID: 2, A_CLOTH: 3, B_CLOTH: 4, CLOTH_SOLID: 5, SELF: 6 } as const;

export interface ContactPoint { x: number; y: number; z: number; nx: number; ny: number; nz: number; depth: number; kind: number }

export class ContactSolver {
  private hash = [new SpatialHash(), new SpatialHash()];
  private clothHash = new SpatialHash();
  /** 点–surfel 接触: [粒子, 相手の物体, 近傍数] と近傍の一覧 */
  private q = new Int32Array(3 * 1024);
  private nb = new Int32Array(K * 1024);
  private nq = 0;
  private pairs = new Int32Array(4096);
  private np = 0;
  private solids = new Int32Array(4096);
  private ns = 0;
  private W = new Float64Array(K);
  private skip = new Int32Array(0);
  private closest = new Int32Array(0);
  private round = 0;
  private bodyR = [0, 0];
  private clothIds = new Int32Array(0);
  /** バッチ内の最大接触数 */
  hits = new Float32Array(7);
  private cur = new Float32Array(7);
  /** デバッグ表示が要求したときだけ記録する */
  record: ContactPoint[] | null = null;

  /** 衝突則に使う接触法線の合計。[A–固体, B–固体, B→A] × (xyz, 件数) */
  readonly push = new Float64Array(12);

  constructor(private w: World) {}

  private touch(slot: number, sign: number, nx: number, ny: number, nz: number): void {
    const o = slot * 4, p = this.push;
    p[o] += nx * sign; p[o + 1] += ny * sign; p[o + 2] += nz * sign; p[o + 3]++;
  }

  get count(): number { return this.nq + this.np + this.ns; }

  beginBatch(): void { this.hits.fill(0); }

  broadphase(): void {
    const w = this.w;
    this.nq = this.ns = 0;
    // 自己衝突の候補は相対速度が小さいので、余裕を広げて 1 回おきに作り直す
    const self = this.round++ % 2 === 0;
    if (self) this.np = 0;
    const box = w.bodies.map((b, id) => {
      this.bodyR[id] = Math.max(0.21, b.topo.spacing * 1.9) * Math.max(0.85, b.size);
      this.hash[id].build(w.x, b.surface, b.surface.length, 0.3);
      return aabb(w.x, b.surface);
    });
    for (const b of [0, 1]) this.queryPoints(w.bodies[b].surface, w.bodies[b].surface.length, 1 - b, box[1 - b]);
    if (w.clothActive && w.cloth) {
      if (this.clothIds.length !== w.cloth.count) this.clothIds = Int32Array.from({ length: w.cloth.count }, (_, i) => i + w.clothOffset);
      for (const b of [0, 1]) this.queryPoints(this.clothIds, this.clothIds.length, b, box[b]);
      if (self) this.clothPairs();
    }
    if (self) for (const b of [0, 1]) this.jellySelf(b);
    this.findSolids();
  }

  /**
   * 点ごとに最も近い surfel を求め、その静止形状での近傍 K 個を接触面の台とする。
   * 前回の最近点から表面グラフ上を降りていくので、触れ続けている点はハッシュ探索が要らない。
   * 局所解にはまらないよう、8 回に 1 回は空間ハッシュで探し直す。
   */
  private queryPoints(ids: Int32Array, n: number, body: number, bx: number[]): void {
    const w = this.w, { x, v, sub } = w, b = w.bodies[body], R = 0.3, H = this.hash[body], nbr = b.surfNbr;
    const near = b.topo.spacing * 0.75 * b.size + SKIN + MARGIN + 0.03, near2 = near * near;
    if (this.skip.length !== w.n * 2) { this.skip = new Int32Array(w.n * 2); this.closest = new Int32Array(w.n * 2).fill(-1); }
    const { skip, closest } = this;
    let bodySpeed = 0;
    for (const s of b.surface) { const m = v[s * 3] ** 2 + v[s * 3 + 1] ** 2 + v[s * 3 + 2] ** 2; if (m > bodySpeed) bodySpeed = m; }
    bodySpeed = Math.sqrt(bodySpeed);
    for (let a = 0; a < n; a++) {
      const i = ids[a], key = i * 2 + body;
      // 前回測った距離と速さから、まだ届かないと分かる点は探索を省く
      if (skip[key] > sub) continue;
      const k = i * 3, X = x[k], Y = x[k + 1], Z = x[k + 2];
      if (X < bx[0] - R || X > bx[3] + R || Y < bx[1] - R || Y > bx[4] + R || Z < bx[2] - R || Z > bx[5] + R) { closest[key] = -1; continue; }
      let c = closest[key], min = R * R;
      if (c >= 0 && ((this.round + i) & 7) !== 0) {
        const q = c * 3; min = (x[q] - X) ** 2 + (x[q + 1] - Y) ** 2 + (x[q + 2] - Z) ** 2;
        for (let guard = 0; guard < 12; guard++) {
          const o = (c - b.offset) * K, from = c;
          for (let r = 1; r < K; r++) {
            const j = nbr[o + r], t = j * 3, dx = x[t] - X, dy = x[t + 1] - Y, dz = x[t + 2] - Z, d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < min) { min = d2; c = j; }
          }
          if (c === from) break;
        }
      } else {
        c = -1;
        const m = H.query(X, Y, Z, R), cand = H.result;
        for (let r = 0; r < m; r++) {
          const t = cand[r] * 3, dx = x[t] - X, dy = x[t + 1] - Y, dz = x[t + 2] - Z, d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < min) { min = d2; c = cand[r]; }
        }
      }
      if (min >= near2) {
        const sp = Math.sqrt(v[k] * v[k] + v[k + 1] * v[k + 1] + v[k + 2] * v[k + 2]);
        skip[key] = sub + Math.min(24, Math.floor((Math.sqrt(min) - near) / ((sp + bodySpeed + 1.5) * w.h)));
        closest[key] = -1;
        continue;
      }
      closest[key] = c;
      if ((this.nq + 1) * K > this.nb.length) { this.nb = grow(this.nb); this.q = grow(this.q); }
      const o = this.nq * K, s = (c - b.offset) * K;
      for (let r = 0; r < K; r++) this.nb[o + r] = nbr[s + r];
      this.q[this.nq * 3] = i; this.q[this.nq * 3 + 1] = body; this.q[this.nq * 3 + 2] = K;
      this.nq++;
    }
  }

  /**
   * いまの配置での点と面の接触を、法線と配分を固定した平面として書き出す (NeDO 用)。
   * 間隔は gap = n·(x_i − Σ b_k x_k) + c。1 件 = [点, 物体, 近傍 K 個] と [n, c, b_k …]
   */
  planes(): { n: number; ids: Int32Array; val: Float32Array } {
    const w = this.w, { x, normals: N } = w, ids: number[] = [], val: number[] = [];
    for (let q = 0; q < this.nq; q++) {
      const i = this.q[q * 3], body = this.q[q * 3 + 1], o = q * K, I = i * 3, iR2 = 1 / this.bodyR[body] ** 2;
      let sw = 0, dp = 0; const n = [0, 0, 0], pc = [0, 0, 0], W: number[] = [];
      for (let k = 0; k < K; k++) {
        const j = this.nb[o + k] * 3, d = [x[I] - x[j], x[I + 1] - x[j + 1], x[I + 2] - x[j + 2]], t = 1 - (d[0] ** 2 + d[1] ** 2 + d[2] ** 2) * iR2, wt = t > 0 ? t * t * t : 0;
        W.push(wt); sw += wt; for (let c = 0; c < 3; c++) { n[c] += wt * N[j + c]; pc[c] += wt * x[j + c]; dp += wt * N[j + c] * d[c]; }
      }
      if (sw < 1e-3) continue;
      const nl = Math.hypot(n[0], n[1], n[2]) / sw; if (nl < 0.25) continue;
      for (let c = 0; c < 3; c++) { n[c] /= sw * nl; pc[c] /= sw; }
      const cloth = i >= w.clothOffset;
      if (!cloth && N[I] * n[0] + N[I + 1] * n[1] + N[I + 2] * n[2] > 0.35) continue;
      const flat = n[0] * (x[I] - pc[0]) + n[1] * (x[I + 1] - pc[1]) + n[2] * (x[I + 2] - pc[2]);
      const gap = 0.5 * (flat + dp / (sw * nl)) - (cloth ? SKIN + w.cloth!.thickness : SKIN * 1.7);
      ids.push(i, body); val.push(n[0], n[1], n[2], gap - flat);
      for (let k = 0; k < K; k++) { ids.push(this.nb[o + k]); val.push(W[k] / sw); }
    }
    return { n: ids.length / (K + 2), ids: new Int32Array(ids), val: new Float32Array(val) };
  }

  /** 接触の検出を伴わない反復のために、最後の補正だけを行う (NeDO 用) */
  project(): void { this.cur.fill(0); this.solvePoints(); this.solvePairs(); this.solveSolids(); for (let i = 0; i < 7; i++) this.hits[i] = Math.max(this.hits[i], this.cur[i]); }

  private pushPair(a: number, b: number): void {
    if (this.np * 2 + 2 > this.pairs.length) this.pairs = grow(this.pairs);
    this.pairs[this.np * 2] = a; this.pairs[this.np * 2 + 1] = b; this.np++;
  }

  private clothPairs(): void {
    const w = this.w, c = w.cloth!, { x } = w, r = c.selfDist + 0.045, r2 = r * r;
    this.clothHash.build(x, this.clothIds, c.count, r);
    const near = (2.1 * Math.max(c.spec.width / (c.nx - 1), c.spec.depth / (c.nz - 1))) ** 2, rest = c.rest, off = w.clothOffset;
    for (let a = 0; a < c.count; a++) {
      const i = a + off, k = i * 3, X = x[k], Y = x[k + 1], Z = x[k + 2], A = a * 3;
      const m = this.clothHash.query(X, Y, Z, r), res = this.clothHash.result;
      for (let t = 0; t < m; t++) {
        const j = res[t];
        if (j <= i) continue;
        const q = j * 3, dx = x[q] - X, dy = x[q + 1] - Y, dz = x[q + 2] - Z;
        if (dx * dx + dy * dy + dz * dz > r2) continue;
        const B = (j - off) * 3, rx = rest[A] - rest[B], rz = rest[A + 2] - rest[B + 2];
        // 織り目で隣り合う粒子は伸縮拘束に任せる
        if (rx * rx + rz * rz >= near) this.pushPair(i, j);
      }
    }
  }

  private jellySelf(id: number): void {
    const w = this.w, b = w.bodies[id], { x } = w, rest = b.topo.rest, H = this.hash[id];
    const r = 0.1 * b.size, r2 = r * r;
    for (const i of b.surface) {
      const k = i * 3, m = H.query(x[k], x[k + 1], x[k + 2], r);
      for (let t = 0; t < m; t++) {
        const j = H.result[t];
        if (j <= i) continue;
        const q = j * 3, d2 = (x[q] - x[k]) ** 2 + (x[q + 1] - x[k + 1]) ** 2 + (x[q + 2] - x[k + 2]) ** 2;
        if (d2 > r2) continue;
        const A = (i - b.offset) * 3, B = (j - b.offset) * 3;
        if ((rest[A] - rest[B]) ** 2 + (rest[A + 1] - rest[B + 1]) ** 2 + (rest[A + 2] - rest[B + 2]) ** 2 < 0.09) continue;
        this.pushPair(i, j);
      }
    }
  }

  private findSolids(): void {
    const w = this.w, out = [0, 0, 0, 0];
    w.frames.forEach((f, fi) => {
      if (!f.collide) return;
      // 高速で動く治具のぶん余裕を広げる
      const mv = Math.hypot(f.pos[0] - f.ppos[0], f.pos[1] - f.ppos[1], f.pos[2] - f.ppos[2]) * 5;
      const mg = SKIN + 0.12 + mv;
      const br = Math.hypot(f.half[0], f.half[1], f.half[2]) + f.round + mg;
      for (let i = 0; i < w.n; i++) {
        const g = w.group[i];
        if (!(f.mask & (1 << g))) continue;
        if (g === 2 && !w.clothActive) { i = w.ropeOffset - 1; continue; } // g が布なら必ず前進する
        const k = i * 3;
        const dx = w.x[k] - f.pos[0], dy = w.x[k + 1] - f.pos[1], dz = w.x[k + 2] - f.pos[2];
        if (dx * dx + dy * dy + dz * dz > br * br) continue;
        if (sdf(f, w.x[k], w.x[k + 1], w.x[k + 2], out) > mg) continue;
        if (this.ns * 2 + 2 > this.solids.length) this.solids = grow(this.solids);
        this.solids[this.ns * 2] = i; this.solids[this.ns * 2 + 1] = fi; this.ns++;
      }
    });
  }

  solve(): void {
    this.cur.fill(0);
    this.solvePoints();
    this.solvePairs();
    this.solveSolids();
    for (let i = 0; i < 7; i++) if (this.cur[i] > this.hits[i]) this.hits[i] = this.cur[i];
  }

  private solvePoints(): void {
    const w = this.w, { x, p, w: im, normals: N } = w, { q, nb, W } = this;
    const cloth = w.cloth, muC = w.cfg.common.clothFriction;
    for (let c = 0; c < this.nq; c++) {
      const i = q[c * 3], body = q[c * 3 + 1], m = q[c * 3 + 2], o = c * K, I = i * 3;
      const X = x[I], Y = x[I + 1], Z = x[I + 2], R = this.bodyR[body], iR2 = 1 / (R * R);
      let sw = 0, px = 0, py = 0, pz = 0, nx = 0, ny = 0, nz = 0, dp = 0;
      for (let k = 0; k < m; k++) {
        const j = nb[o + k] * 3;
        const dx = X - x[j], dy = Y - x[j + 1], dz = Z - x[j + 2];
        const t = 1 - (dx * dx + dy * dy + dz * dz) * iR2;
        if (t <= 0) { W[k] = 0; continue; }
        const wt = t * t * t; W[k] = wt; sw += wt;
        px += wt * x[j]; py += wt * x[j + 1]; pz += wt * x[j + 2];
        nx += wt * N[j]; ny += wt * N[j + 1]; nz += wt * N[j + 2];
        dp += wt * (N[j] * dx + N[j + 1] * dy + N[j + 2] * dz);
      }
      if (sw < 1e-3) continue;
      const is = 1 / sw, nl = Math.sqrt(nx * nx + ny * ny + nz * nz) * is;
      if (nl < 0.25) continue;
      const inl = is / nl; nx *= inl; ny *= inl; nz *= inl;
      const isCloth = i >= w.clothOffset;
      if (!isCloth) {
        // 同じ向きの面どうしは裏側から触れているだけなので無視する
        if (N[I] * nx + N[I + 1] * ny + N[I + 2] * nz > 0.35) continue;
      }
      const h = isCloth ? SKIN + cloth!.thickness : SKIN * 1.7;
      const d1 = nx * (X - px * is) + ny * (Y - py * is) + nz * (Z - pz * is);
      const C = 0.5 * (d1 + (dp * is) / nl) - h;
      if (C >= 0) continue;
      const Cc = C < -0.03 ? -0.03 : C;
      let ws = im[i], rx = X - p[I], ry = Y - p[I + 1], rz = Z - p[I + 2];
      for (let k = 0; k < m; k++) {
        if (W[k] === 0) continue;
        const b = (W[k] *= is), jn = nb[o + k], j = jn * 3;
        ws += b * b * im[jn];
        rx -= b * (x[j] - p[j]); ry -= b * (x[j + 1] - p[j + 1]); rz -= b * (x[j + 2] - p[j + 2]);
      }
      const l = -Cc / ws;
      // クーロン摩擦: 法線補正に比例する上限まで接線方向のずれを打ち消す
      const rn = rx * nx + ry * ny + rz * nz;
      const tx = rx - rn * nx, ty = ry - rn * ny, tz = rz - rn * nz, tl = Math.sqrt(tx * tx + ty * ty + tz * tz);
      const other = w.jelly[body];
      // 湿ったゼリーは布に貼り付くので、乾いた面どうしより強く引きずる
      const mu = isCloth ? CLOTH_GRIP * Math.sqrt(muC * other.friction) : Math.sqrt(other.friction * w.jelly[1 - body].friction);
      const fr = tl > 1e-9 ? -Math.min(1, (mu * -Cc) / tl) / ws : 0;
      const ix = nx * l + tx * fr, iy = ny * l + ty * fr, iz = nz * l + tz * fr;
      x[I] += ix * im[i]; x[I + 1] += iy * im[i]; x[I + 2] += iz * im[i];
      for (let k = 0; k < m; k++) {
        if (W[k] === 0) continue;
        const jn = nb[o + k], j = jn * 3, s = W[k] * im[jn];
        x[j] -= ix * s; x[j + 1] -= iy * s; x[j + 2] -= iz * s;
      }
      if (!isCloth) this.touch(2, body ? 1 : -1, nx, ny, nz);
      this.cur[isCloth ? 3 + body : 0]++;
      if (this.record) this.record.push({ x: X - nx * h, y: Y - ny * h, z: Z - nz * h, nx, ny, nz, depth: -C, kind: isCloth ? 3 + body : 0 });
    }
  }

  private solvePairs(): void {
    const w = this.w, { x, p, w: im } = w, { pairs } = this;
    const dc = w.cloth?.selfDist ?? 0, mu = w.cfg.common.clothFriction;
    for (let c = 0; c < this.np; c++) {
      const i = pairs[c * 2], j = pairs[c * 2 + 1], a = i * 3, b = j * 3;
      const D = i >= w.clothOffset ? dc : 0.08;
      const dx = x[a] - x[b], dy = x[a + 1] - x[b + 1], dz = x[a + 2] - x[b + 2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 >= D * D || d2 < 1e-14) continue;
      const d = Math.sqrt(d2), C = d - D, il = 1 / d, wa = im[i], wb = im[j], ws = 1 / (wa + wb);
      const nx = dx * il, ny = dy * il, nz = dz * il;
      const rx = dx - p[a] + p[b], ry = dy - p[a + 1] + p[b + 1], rz = dz - p[a + 2] + p[b + 2], rn = rx * nx + ry * ny + rz * nz;
      const tx = rx - rn * nx, ty = ry - rn * ny, tz = rz - rn * nz, tl = Math.sqrt(tx * tx + ty * ty + tz * tz);
      const f = tl > 1e-9 ? Math.min(1, (-C * mu) / tl) : 0;
      const ix = (-C * nx - tx * f) * ws, iy = (-C * ny - ty * f) * ws, iz = (-C * nz - tz * f) * ws;
      x[a] += ix * wa; x[a + 1] += iy * wa; x[a + 2] += iz * wa;
      x[b] -= ix * wb; x[b + 1] -= iy * wb; x[b + 2] -= iz * wb;
      this.cur[6]++;
    }
  }

  private solveSolids(): void {
    const w = this.w, { x, p, w: im, group } = w;
    const out = [0, 0, 0, 0], loc = [0, 0, 0], pw = [0, 0, 0];
    for (let c = 0; c < this.ns; c++) {
      const i = this.solids[c * 2], f = w.frames[this.solids[c * 2 + 1]], k = i * 3, g = group[i];
      const rad = g < 2 ? SKIN : g === 2 ? w.cloth!.thickness + 0.004 : 0.02;
      const X = x[k], Y = x[k + 1], Z = x[k + 2];
      const C = sdf(f, X, Y, Z, out) - rad;
      if (C >= 0) continue;
      const nx = out[0], ny = out[1], nz = out[2];
      const dn = Math.min(-C, 0.05);
      rotateInv(f.quat, X - f.pos[0], Y - f.pos[1], Z - f.pos[2], loc);
      rotate(f.pquat, loc[0], loc[1], loc[2], pw);
      // 治具の表面が 1 サブステップで動いた量
      const sx = X - pw[0] - f.ppos[0], sy = Y - pw[1] - f.ppos[1], sz = Z - pw[2] - f.ppos[2];
      const rx = X - p[k] - sx, ry = Y - p[k + 1] - sy, rz = Z - p[k + 2] - sz, rn = rx * nx + ry * ny + rz * nz;
      const tx = rx - rn * nx, ty = ry - rn * ny, tz = rz - rn * nz, tl = Math.sqrt(tx * tx + ty * ty + tz * tz);
      const mu = (g < 2 ? JELLY_GRIP * w.jelly[g].friction : w.cfg.common.clothFriction) * f.friction;
      const fr = tl > 1e-9 ? Math.min(1, (dn * mu) / tl) : 0;
      let share = 1;
      if (f.dyn >= 0 && Math.abs(ny) > 0.5) {
        const wp = im[f.dyn]; share = im[i] / (im[i] + wp);
        x[f.dyn * 3 + 1] -= ny * dn * (1 - share); f.pos[1] = x[f.dyn * 3 + 1];
      }
      x[k] += nx * dn * share - tx * fr; x[k + 1] += ny * dn * share - ty * fr; x[k + 2] += nz * dn * share - tz * fr;
      if (g < 2 && f.restitution > 0) this.touch(g, 1, nx, ny, nz);
      if (g < 3) this.cur[g === 2 ? 5 : 1 + g]++;
      if (this.record) this.record.push({ x: X - nx * rad, y: Y - ny * rad, z: Z - nz * rad, nx, ny, nz, depth: -C, kind: g === 2 ? 5 : 1 + g });
    }
  }
}

function grow(a: Int32Array): Int32Array<ArrayBuffer> { const b = new Int32Array(a.length * 2); b.set(a); return b; }

function aabb(x: Float32Array, ids: Int32Array): number[] {
  const b = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9];
  for (const i of ids) for (let c = 0; c < 3; c++) { const v = x[i * 3 + c]; if (v < b[c]) b[c] = v; if (v > b[c + 3]) b[c + 3] = v; }
  return b;
}

const L = [0, 0, 0];
/** フレーム形状までの符号付き距離。out = [法線 xyz] */
export function sdf(f: Frame, X: number, Y: number, Z: number, out: number[]): number {
  rotateInv(f.quat, X - f.pos[0], Y - f.pos[1], Z - f.pos[2], L);
  let nx = 0, ny = 1, nz = 0, d = 0;
  const [a, b, c] = L, r = f.round;
  if (f.kind === 'box') {
    const qx = Math.abs(a) - f.half[0] + r, qy = Math.abs(b) - f.half[1] + r, qz = Math.abs(c) - f.half[2] + r;
    const mx = Math.max(qx, 0), my = Math.max(qy, 0), mz = Math.max(qz, 0), l = Math.sqrt(mx * mx + my * my + mz * mz);
    if (l > 1e-9) { nx = (mx / l) * Math.sign(a); ny = (my / l) * Math.sign(b); nz = (mz / l) * Math.sign(c); d = l - r; }
    else if (qy >= qx && qy >= qz) { ny = Math.sign(b) || 1; d = qy - r; }
    else if (qx >= qz) { nx = Math.sign(a) || 1; ny = 0; d = qx - r; }
    else { nz = Math.sign(c) || 1; ny = 0; d = qz - r; }
  } else if (f.kind === 'cyl') {
    const rr = Math.sqrt(a * a + c * c), q = rr - f.half[0] + r, qy = Math.abs(b) - f.half[1] + r;
    const mx = Math.max(q, 0), my = Math.max(qy, 0), l = Math.sqrt(mx * mx + my * my);
    let nr = 0; ny = 0;
    if (l > 1e-9) { nr = mx / l; ny = (my / l) * Math.sign(b); d = l - r; }
    else if (qy >= q) { ny = Math.sign(b) || 1; d = qy - r; } else { nr = 1; d = q - r; }
    if (rr > 1e-9) { nx = (nr * a) / rr; nz = (nr * c) / rr; }
  } else {
    const cx = f.kind === 'capsule' ? Math.max(-f.half[0], Math.min(f.half[0], a)) : 0;
    const ex = a - cx, l = Math.sqrt(ex * ex + b * b + c * c);
    if (l > 1e-9) { nx = ex / l; ny = b / l; nz = c / l; }
    d = l - r;
  }
  rotate(f.quat, nx, ny, nz, out);
  return d;
}

/** 静止形状での表面の K 近傍を前計算する */
export function surfaceNeighbors(topo: JellyTopology, offset: number): Int32Array {
  const out = new Int32Array(topo.nodeCount * K).fill(-1), { rest, surface } = topo;
  for (const i of surface) {
    const d = Array.from(surface, (j) => [(rest[i * 3] - rest[j * 3]) ** 2 + (rest[i * 3 + 1] - rest[j * 3 + 1]) ** 2 + (rest[i * 3 + 2] - rest[j * 3 + 2]) ** 2, j] as const);
    d.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    for (let k = 0; k < K; k++) out[i * K + k] = d[k][1] + offset;
  }
  return out;
}
