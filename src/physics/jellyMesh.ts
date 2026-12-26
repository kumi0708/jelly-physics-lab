import type { ShapeId } from './types';

/**
 * ゼリーの形状生成。
 *
 * 断面方向は同心六角リング、縦方向は層で区切った三角柱を作り、各三角柱を 3 つの
 * 四面体へ分割する。描画用の表面は同じ形状関数から高解像度で別に生成し、
 * MLS (Moving Least Squares) 形状関数で物理節点へ結び付ける。
 */

/** 物理節点は描画表面より SKIN だけ内側にある */
export const SKIN = 0.045;

interface ShapeSpec {
  height: number; rBottom: number; rTop: number;
  roundTop: number; roundBottom: number;
  flutes: number; fluteDepth: number;
  /** 2 で円、大きいほど四角い断面 */
  power: number;
}

const SPECS: Record<ShapeId, ShapeSpec> = {
  mold: { height: 0.86, rBottom: 0.68, rTop: 0.47, roundTop: 0.62, roundBottom: 0.12, flutes: 12, fluteDepth: 0.062, power: 2 },
  pudding: { height: 0.8, rBottom: 0.68, rTop: 0.49, roundTop: 0.22, roundBottom: 0.1, flutes: 0, fluteDepth: 0, power: 2 },
  dome: { height: 0.86, rBottom: 0.66, rTop: 0.62, roundTop: 1.12, roundBottom: 0.3, flutes: 0, fluteDepth: 0, power: 2 },
  block: { height: 0.8, rBottom: 0.56, rTop: 0.56, roundTop: 0.12, roundBottom: 0.12, flutes: 0, fluteDepth: 0, power: 7 },
};

const CORNER = 9; // 縦断面の角を丸める超楕円の次数

/** (u, q) ∈ [0,1]×[-1,1] と方位角から形状上の点を返す */
function shapePoint(sp: ShapeSpec, u: number, q: number, th: number, inset: number, flute: boolean, out: number[]): void {
  const k = q > 0 ? sp.roundTop : sp.roundBottom;
  const U = u * Math.sqrt(Math.max(0, 1 - (k * q * q) / 2));
  const Q = q * Math.sqrt(Math.max(0, 1 - (Math.min(k, 1) * u * u) / 2));
  const h2 = sp.height / 2;
  const y01 = (Q + 1) / 2;
  let r = sp.rBottom + (sp.rTop - sp.rBottom) * y01;
  if (sp.power !== 2) {
    const c = Math.abs(Math.cos(th)), s = Math.abs(Math.sin(th));
    r *= Math.pow(Math.pow(c, sp.power) + Math.pow(s, sp.power), -1 / sp.power);
  }
  if (flute && sp.flutes) {
    // 上面中央では溝を消し、縁に向かって深くする
    const edge = Math.min(1, Math.max(0, (u - 0.25) / 0.6));
    const f = Math.pow(Math.abs(Math.cos((sp.flutes * th) / 2)), 0.75) * 2 - 1.85; // 山は接触面より外へ出さず、溝だけを彫る
    r *= 1 + sp.fluteDepth * f * edge * edge * (3 - 2 * edge);
  }
  const rs = (r - inset) / r;
  out[0] = U * r * rs * Math.cos(th);
  out[1] = h2 + Q * (h2 - inset);
  out[2] = U * r * rs * Math.sin(th);
}

export interface JellyTopology {
  shape: ShapeId;
  nodeCount: number;
  rest: Float32Array;
  tets: Uint32Array;
  tetVol: Float32Array;
  edges: Uint32Array;
  edgeLen: Float32Array;
  /** 表面節点の番号 */
  surface: Uint32Array;
  /** 外向きの表面三角形 (節点番号) */
  surfTris: Uint32Array;
  /** 各節点の質量割合 (合計 1) */
  massFrac: Float32Array;
  volume: number;
  /** 表面節点の代表間隔 */
  spacing: number;
  /** 上面中央 / 底面 / 上面の節点 (固定に使用) */
  topCenter: number[];
  topCap: number[];
  bottomCap: number[];
  clusters: { nodes: Uint32Array }[];
  height: number;
  radius: number;
}

export function buildJellyTopology(shape: ShapeId, rings: number, layers: number): JellyTopology {
  const sp = SPECS[shape];
  const perLayer = 1 + 3 * rings * (rings + 1);
  const n = perLayer * (layers + 1);
  const rest = new Float32Array(n * 3);
  const tmp = [0, 0, 0];
  const ringStart = (k: number) => (k === 0 ? 0 : 1 + 3 * k * (k - 1));

  for (let l = 0; l <= layers; l++) {
    const q0 = (2 * l) / layers - 1;
    for (let k = 0; k <= rings; k++) {
      const cnt = k === 0 ? 1 : 6 * k;
      const u0 = k / rings;
      for (let m = 0; m < cnt; m++) {
        const th = (2 * Math.PI * m) / cnt;
        // 正方形断面の角を超楕円へ引き込む
        const mx = Math.max(u0, Math.abs(q0));
        const ln = Math.pow(Math.pow(u0, CORNER) + Math.pow(Math.abs(q0), CORNER), 1 / CORNER);
        const s = ln > 0 ? mx / ln : 1;
        shapePoint(sp, u0 * s, q0 * s, th, SKIN, false, tmp);
        rest.set(tmp, (l * perLayer + ringStart(k) + m) * 3);
      }
    }
  }

  // 円盤の三角形分割
  const disc: number[][] = [];
  for (let k = 1; k <= rings; k++) {
    const o = ringStart(k), i0 = ringStart(k - 1), no = 6 * k, ni = Math.max(1, 6 * (k - 1));
    for (let s = 0; s < 6; s++) for (let i = 0; i < k; i++) {
      const a = o + ((s * k + i) % no), b = o + ((s * k + i + 1) % no);
      const c = k === 1 ? 0 : i0 + ((s * (k - 1) + i) % ni);
      disc.push([a, b, c]);
      if (i < k - 1) disc.push([b, i0 + ((s * (k - 1) + i + 1) % ni), c]);
    }
  }

  const tets: number[] = [];
  for (let l = 0; l < layers; l++) for (const t of disc) {
    // 番号順に並べると隣接する三角柱どうしで対角線が一致する
    const [a, b, c] = [...t].sort((x, y) => x - y);
    const lo = l * perLayer, hi = lo + perLayer;
    tets.push(lo + a, lo + b, lo + c, hi + c, lo + a, lo + b, hi + b, hi + c, lo + a, hi + a, hi + b, hi + c);
  }
  const tetArr = new Uint32Array(tets);
  const nt = tetArr.length / 4;
  const tetVol = new Float32Array(nt);
  const massFrac = new Float32Array(n);
  let volume = 0;
  for (let t = 0; t < nt; t++) {
    let v = tetVolume(rest, tetArr, t);
    if (v < 0) {
      const x = tetArr[t * 4 + 2]; tetArr[t * 4 + 2] = tetArr[t * 4 + 3]; tetArr[t * 4 + 3] = x; v = -v;
    }
    tetVol[t] = v; volume += v;
    for (let k = 0; k < 4; k++) massFrac[tetArr[t * 4 + k]] += v / 4;
  }
  // 極端に軽い節点を避けるため平均へ少し寄せる
  for (let i = 0; i < n; i++) massFrac[i] = 0.7 * (massFrac[i] / volume) + 0.3 / n;

  // 辺
  const seen = new Set<number>();
  const edges: number[] = [];
  const pairs = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
  for (let t = 0; t < nt; t++) for (const [p, q] of pairs) {
    const a = tetArr[t * 4 + p], b = tetArr[t * 4 + q];
    const key = Math.min(a, b) * n + Math.max(a, b);
    if (!seen.has(key)) { seen.add(key); edges.push(Math.min(a, b), Math.max(a, b)); }
  }
  const edgeArr = new Uint32Array(edges);
  const edgeLen = new Float32Array(edges.length / 2);
  for (let e = 0; e < edgeLen.length; e++) edgeLen[e] = dist(rest, edgeArr[e * 2], edgeArr[e * 2 + 1]);

  // 表面三角形 = 1 つの四面体にしか属さない面
  const faces = new Map<string, [number, number, number]>();
  const fv = [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]];
  for (let t = 0; t < nt; t++) for (const f of fv) {
    const a = tetArr[t * 4 + f[0]], b = tetArr[t * 4 + f[1]], c = tetArr[t * 4 + f[2]];
    const key = [a, b, c].sort((x, y) => x - y).join(',');
    if (faces.has(key)) faces.delete(key); else faces.set(key, [a, b, c]);
  }
  const surfTris = new Uint32Array(faces.size * 3);
  const surfSet = new Set<number>();
  let i = 0, area = 0;
  for (const f of faces.values()) { surfTris.set(f, i); i += 3; f.forEach((v) => surfSet.add(v)); area += triArea(rest, f); }
  const surface = new Uint32Array([...surfSet].sort((a, b) => a - b));
  const spacing = Math.sqrt((area / surface.length) * 1.155);

  const layerNodes = (l: number, maxRing: number) => {
    const r: number[] = [];
    for (let j = 0; j < ringStart(maxRing + 1); j++) r.push(l * perLayer + j);
    return r;
  };
  const capRing = Math.max(1, Math.round(rings * 0.55));

  return {
    shape, nodeCount: n, rest, tets: tetArr, tetVol, edges: edgeArr, edgeLen, surface, surfTris, massFrac, volume, spacing,
    topCenter: layerNodes(layers, Math.max(1, Math.round(rings * 0.62))),
    topCap: layerNodes(layers, rings - 1),
    bottomCap: layerNodes(0, rings),
    clusters: buildClusters(rest, n, capRing),
    height: sp.height, radius: sp.rBottom,
  };
}

/** 互いに重なり合う領域クラスタを最遠点サンプリングで選ぶ */
function buildClusters(rest: Float32Array, n: number, _cap: number): { nodes: Uint32Array }[] {
  const target = 11, radius = 0.5;
  const d = new Float32Array(n).fill(Infinity);
  const centers: number[] = [];
  let next = 0;
  for (let c = 0; c < target; c++) {
    centers.push(next);
    let best = -1;
    for (let i = 0; i < n; i++) {
      d[i] = Math.min(d[i], dist(rest, i, next));
      if (d[i] > best) { best = d[i]; }
    }
    next = d.indexOf(best);
  }
  const out = centers.map((c) => {
    const nodes: number[] = [];
    for (let i = 0; i < n; i++) if (dist(rest, i, c) < radius) nodes.push(i);
    return { nodes: new Uint32Array(nodes) };
  });
  // 全体の形を覚える大域クラスタ
  out.push({ nodes: Uint32Array.from({ length: n }, (_, i) => i) });
  return out;
}

export interface VisualMesh {
  vertexCount: number;
  rest: Float32Array;
  indices: Uint32Array;
  /** 頂点あたり bindK 個の節点番号と重み */
  bindIdx: Uint16Array;
  bindW: Float32Array;
  bindK: number;
}

/** 1 頂点を支える節点数。少ないと上面で近傍が同一平面に並び、奥行きの外挿で表面にトゲが出る */
export const BIND_K = 26;

/** 高解像度の描画表面を生成し、物理節点へ MLS で結び付ける */
export function buildVisualMesh(topo: JellyTopology, nu: number, nv: number): VisualMesh {
  const sp = SPECS[topo.shape];
  // 断面の輪郭を等弧長で取り直す
  const prof: [number, number][] = [];
  const dense = 2000;
  const pts: number[][] = [];
  const acc: number[] = [0];
  const tmp = [0, 0, 0];
  for (let i = 0; i <= dense; i++) {
    const a = -Math.PI / 2 + (Math.PI * i) / dense;
    const u = Math.pow(Math.max(0, Math.cos(a)), 2 / CORNER);
    const q = Math.sign(Math.sin(a)) * Math.pow(Math.abs(Math.sin(a)), 2 / CORNER);
    shapePoint(sp, i === 0 || i === dense ? 0 : u, q, 0, 0, false, tmp);
    pts.push([u, q, tmp[0], tmp[1]]);
    if (i > 0) acc.push(acc[i - 1] + Math.hypot(tmp[0] - pts[i - 1][2], tmp[1] - pts[i - 1][3]));
  }
  const total = acc[dense];
  let j = 0;
  for (let i = 0; i <= nv; i++) {
    const s = (total * i) / nv;
    while (j < dense - 1 && acc[j + 1] < s) j++;
    const f = Math.min(1, Math.max(0, (s - acc[j]) / Math.max(1e-9, acc[j + 1] - acc[j])));
    prof.push([pts[j][0] + (pts[j + 1][0] - pts[j][0]) * f, pts[j][1] + (pts[j + 1][1] - pts[j][1]) * f]);
  }

  const count = 2 + (nv - 1) * nu;
  const rest = new Float32Array(count * 3);
  shapePoint(sp, 0, -1, 0, 0, false, tmp); rest.set(tmp, 0);
  for (let i = 1; i < nv; i++) for (let m = 0; m < nu; m++) {
    shapePoint(sp, prof[i][0], prof[i][1], (2 * Math.PI * m) / nu, 0, true, tmp);
    rest.set(tmp, (1 + (i - 1) * nu + m) * 3);
  }
  shapePoint(sp, 0, 1, 0, 0, false, tmp); rest.set(tmp, (count - 1) * 3);

  const idx: number[] = [];
  for (let m = 0; m < nu; m++) {
    const m1 = (m + 1) % nu;
    idx.push(0, 1 + m, 1 + m1);
    for (let i = 0; i < nv - 2; i++) {
      const a = 1 + i * nu + m, b = 1 + i * nu + m1, c = a + nu, d = b + nu;
      idx.push(a, c, b, b, c, d);
    }
    const o = 1 + (nv - 2) * nu;
    idx.push(o + m, count - 1, o + m1);
  }
  const { idx: bindIdx, w: bindW } = mlsBind(topo.rest, topo.nodeCount, rest, count, topo.spacing * 2.3);
  return { vertexCount: count, rest, indices: new Uint32Array(idx), bindIdx, bindW, bindK: BIND_K };
}

/**
 * 線形再現性を持つ MLS 形状関数 φ_k(X) を求める。
 * Σφ_k = 1 かつ Σφ_k X_k = X なので、任意のアフィン変形を誤差なく再現し、
 * 四面体の境界でも法線が折れない。
 */
export function mlsBind(nodes: Float32Array, n: number, pts: Float32Array, count: number, radius: number): { idx: Uint16Array<ArrayBuffer>; w: Float32Array<ArrayBuffer> } {
  const idx = new Uint16Array(count * BIND_K);
  const w = new Float32Array(count * BIND_K);
  const ds: [number, number][] = [];
  for (let v = 0; v < count; v++) {
    const px = pts[v * 3], py = pts[v * 3 + 1], pz = pts[v * 3 + 2];
    ds.length = 0;
    for (let i = 0; i < n; i++) {
      const d = Math.hypot(nodes[i * 3] - px, nodes[i * 3 + 1] - py, nodes[i * 3 + 2] - pz);
      if (d < radius * 1.8) ds.push([d, i]);
    }
    ds.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const m = Math.min(BIND_K, ds.length);
    // 最後の近傍で重みが 0 になるように半径を決め、近傍の入れ替わりを滑らかにする
    const R = m > 0 ? ds[m - 1][0] * 1.02 + 1e-5 : 1;
    const A = new Float64Array(16);
    const ph: number[] = [];
    for (let k = 0; k < m; k++) {
      const i = ds[k][1], t = 1 - (ds[k][0] / R) ** 2, th = t * t + 1e-5;
      const b = [1, nodes[i * 3] - px, nodes[i * 3 + 1] - py, nodes[i * 3 + 2] - pz];
      for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) A[r * 4 + c] += th * b[r] * b[c];
      ph.push(th);
    }
    for (let r = 1; r < 4; r++) A[r * 5] += 1e-7;
    const sol = solve4(A, [1, 0, 0, 0]);
    let sum = 0;
    for (let k = 0; k < m; k++) {
      const i = ds[k][1];
      const val = ph[k] * (sol[0] + sol[1] * (nodes[i * 3] - px) + sol[2] * (nodes[i * 3 + 1] - py) + sol[3] * (nodes[i * 3 + 2] - pz));
      idx[v * BIND_K + k] = i; w[v * BIND_K + k] = val; sum += val;
    }
    for (let k = 0; k < m; k++) w[v * BIND_K + k] /= sum;
  }
  return { idx, w };
}

function solve4(a: Float64Array, b: number[]): number[] {
  const m = Float64Array.from(a), x = [...b];
  for (let c = 0; c < 4; c++) {
    let p = c;
    for (let r = c + 1; r < 4; r++) if (Math.abs(m[r * 4 + c]) > Math.abs(m[p * 4 + c])) p = r;
    if (p !== c) {
      for (let k = 0; k < 4; k++) { const t = m[c * 4 + k]; m[c * 4 + k] = m[p * 4 + k]; m[p * 4 + k] = t; }
      const t = x[c]; x[c] = x[p]; x[p] = t;
    }
    const d = m[c * 4 + c] || 1e-12;
    for (let r = c + 1; r < 4; r++) {
      const f = m[r * 4 + c] / d;
      for (let k = c; k < 4; k++) m[r * 4 + k] -= f * m[c * 4 + k];
      x[r] -= f * x[c];
    }
  }
  for (let r = 3; r >= 0; r--) {
    for (let k = r + 1; k < 4; k++) x[r] -= m[r * 4 + k] * x[k];
    x[r] /= m[r * 4 + r] || 1e-12;
  }
  return x;
}

export function dist(p: Float32Array, a: number, b: number): number {
  return Math.hypot(p[a * 3] - p[b * 3], p[a * 3 + 1] - p[b * 3 + 1], p[a * 3 + 2] - p[b * 3 + 2]);
}

function triArea(p: Float32Array, f: ArrayLike<number>): number {
  const [a, b, c] = [f[0] * 3, f[1] * 3, f[2] * 3];
  const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
  const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
  return 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
}

export function tetVolume(p: Float32Array, tets: Uint32Array, t: number, offset = 0): number {
  const a = (tets[t * 4] + offset) * 3, b = (tets[t * 4 + 1] + offset) * 3, c = (tets[t * 4 + 2] + offset) * 3, d = (tets[t * 4 + 3] + offset) * 3;
  const x1 = p[b] - p[a], y1 = p[b + 1] - p[a + 1], z1 = p[b + 2] - p[a + 2];
  const x2 = p[c] - p[a], y2 = p[c + 1] - p[a + 1], z2 = p[c + 2] - p[a + 2];
  const x3 = p[d] - p[a], y3 = p[d + 1] - p[a + 1], z3 = p[d + 2] - p[a + 2];
  return ((y1 * z2 - z1 * y2) * x3 + (z1 * x2 - x1 * z2) * y3 + (x1 * y2 - y1 * x2) * z3) / 6;
}
