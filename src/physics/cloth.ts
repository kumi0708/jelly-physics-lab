import type { ClothKind } from './types';

/** 布の格子から粒子・拘束・三角形 (またはネットのひも) を生成する */

export interface ClothSpec {
  kind: ClothKind;
  width: number;
  depth: number;
  spacing: number;
  /** 穴の直径、またはネットの目の幅 */
  holeSize: number;
  center: [number, number, number];
  /** 周囲を枠に固定する */
  framed: boolean;
}

export const MAT_STRETCH = 2;
export const MAT_SHEAR = 3;
export const MAT_BEND = 4;
export const MAT_ROPE = 5;

export interface ClothTopology {
  spec: ClothSpec;
  nx: number;
  nz: number;
  count: number;
  /** 格子 → 粒子番号 (-1 は穴) */
  grid: Int32Array;
  rest: Float32Array;
  edges: Uint32Array;
  edgeLen: Float32Array;
  edgeMat: Uint8Array;
  tris: Uint32Array;
  /** ネット用: 描画するひもの線分 */
  strands: Uint32Array;
  border: number[];
  corners: [number[], number[]];
  /** 粒子ごとの衝突半径 (厚みの半分) */
  thickness: number;
  selfDist: number;
}

export function buildCloth(spec: ClothSpec): ClothTopology {
  let s = spec.spacing;
  let sub = 1;
  if (spec.kind === 'net') {
    sub = Math.max(3, Math.round(spec.holeSize / (spec.spacing * 1.05)));
    s = spec.holeSize / sub;
  }
  const nx0 = Math.round(spec.width / s), nz0 = Math.round(spec.depth / s);
  const cx = Math.round(nx0 / sub), cz = Math.round(nz0 / sub);
  const nx = cx * sub + 1, nz = cz * sub + 1;
  const dx = spec.width / (nx - 1), dz = spec.depth / (nz - 1);

  // 穴の中心 (千鳥配置)
  const holes: [number, number][] = [];
  const r = spec.holeSize / 2;
  if (spec.kind === 'holes') {
    const pitch = Math.max(spec.holeSize * 1.42, spec.holeSize + spec.spacing * 2.6);
    const cols = Math.floor((spec.width - spec.holeSize - 0.2) / pitch) + 1, rows = Math.floor((spec.depth - spec.holeSize - 0.2) / (pitch * 0.87)) + 1;
    for (let j = 0; j < rows; j++) for (let i = 0; i < cols + (j % 2 ? -1 : 0); i++) {
      const w = (cols + (j % 2 ? -1 : 0) - 1) * pitch;
      holes.push([i * pitch - w / 2, (j - (rows - 1) / 2) * pitch * 0.87]);
    }
  }

  const grid = new Int32Array(nx * nz).fill(-1);
  const pos: number[] = [];
  for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
    if (spec.kind === 'net' && i % sub && j % sub) continue;
    let x = i * dx - spec.width / 2, z = j * dz - spec.depth / 2;
    let skip = false;
    for (const [hx, hz] of holes) {
      const d = Math.hypot(x - hx, z - hz);
      if (d < r - 0.5 * s) { skip = true; break; }
      if (d < r + 0.5 * s) { x = hx + ((x - hx) / d) * r; z = hz + ((z - hz) / d) * r; }
    }
    if (skip) continue;
    grid[j * nx + i] = pos.length / 3;
    // 完全な平面だと座屈の方向が決まらないので、決定論的な微小ノイズを与える
    const nY = spec.framed ? 0 : 0.004 * Math.sin(i * 1.7 + j * 2.3) * Math.cos(i * 0.9 - j * 1.1);
    pos.push(spec.center[0] + x, spec.center[1] + nY, spec.center[2] + z);
  }
  const rest = new Float32Array(pos);
  const count = rest.length / 3;
  const at = (i: number, j: number) => (i < 0 || j < 0 || i >= nx || j >= nz ? -1 : grid[j * nx + i]);

  const e: number[] = [], len: number[] = [], mat: number[] = [];
  const add = (a: number, b: number, m: number) => {
    if (a < 0 || b < 0) return;
    e.push(a, b); mat.push(m);
    len.push(Math.hypot(rest[a * 3] - rest[b * 3], rest[a * 3 + 2] - rest[b * 3 + 2]));
  };
  for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
    const a = at(i, j);
    if (a < 0) continue;
    add(a, at(i + 1, j), MAT_STRETCH);
    add(a, at(i, j + 1), MAT_STRETCH);
    if (spec.kind !== 'net') { add(a, at(i + 1, j + 1), MAT_SHEAR); add(at(i + 1, j), at(i, j + 1), MAT_SHEAR); }
    if (at(i + 1, j) >= 0) add(a, at(i + 2, j), MAT_BEND);
    if (at(i, j + 1) >= 0) add(a, at(i, j + 2), MAT_BEND);
  }

  const tris: number[] = [], strands: number[] = [];
  if (spec.kind === 'net') {
    for (let k = 0; k < mat.length; k++) if (mat[k] === MAT_STRETCH) strands.push(e[k * 2], e[k * 2 + 1]);
  } else {
    const inHole = (a: number, b: number, c: number) => {
      const x = (rest[a * 3] + rest[b * 3] + rest[c * 3]) / 3 - spec.center[0];
      const z = (rest[a * 3 + 2] + rest[b * 3 + 2] + rest[c * 3 + 2]) / 3 - spec.center[2];
      return holes.some(([hx, hz]) => Math.hypot(x - hx, z - hz) < r * 0.93);
    };
    const tri = (a: number, b: number, c: number) => { if (a >= 0 && b >= 0 && c >= 0 && !inHole(a, b, c)) tris.push(a, b, c); };
    for (let j = 0; j < nz - 1; j++) for (let i = 0; i < nx - 1; i++) {
      const a = at(i, j), b = at(i + 1, j), c = at(i, j + 1), d = at(i + 1, j + 1);
      if (a >= 0 && d >= 0) { tri(a, c, d); tri(a, d, b); } else { tri(a, c, b); tri(b, c, d); }
    }
  }

  const border: number[] = [];
  const corners: [number[], number[]] = [[], []];
  for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
    const a = at(i, j);
    if (a < 0) continue;
    if (i === 0 || j === 0 || i === nx - 1 || j === nz - 1) border.push(a);
    if (j <= 1 && i < nx * 0.12) corners[0].push(a);
    if (j <= 1 && i > nx * 0.88) corners[1].push(a);
  }
  const ds = Math.min(dx, dz);
  return {
    spec, nx, nz, count, grid, rest, edges: new Uint32Array(e), edgeLen: new Float32Array(len), edgeMat: new Uint8Array(mat),
    tris: new Uint32Array(tris), strands: new Uint32Array(strands), border, corners,
    thickness: spec.kind === 'net' ? 0.024 : 0.021, selfDist: Math.min(0.075, ds * 0.92),
  };
}
