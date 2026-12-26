/** 物理コアで使う最小限のベクトル / 四元数演算 (x, y, z, w) */

export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number];

export function quatAxis(ax: number, ay: number, az: number, angle: number): Quat {
  const s = Math.sin(angle / 2);
  return [ax * s, ay * s, az * s, Math.cos(angle / 2)];
}

export function rotate(q: ArrayLike<number>, x: number, y: number, z: number, out: number[]): void {
  const [qx, qy, qz, qw] = [q[0], q[1], q[2], q[3]];
  const tx = 2 * (qy * z - qz * y), ty = 2 * (qz * x - qx * z), tz = 2 * (qx * y - qy * x);
  out[0] = x + qw * tx + qy * tz - qz * ty;
  out[1] = y + qw * ty + qz * tx - qx * tz;
  out[2] = z + qw * tz + qx * ty - qy * tx;
}

export function rotateInv(q: ArrayLike<number>, x: number, y: number, z: number, out: number[]): void {
  const [qx, qy, qz, qw] = [-q[0], -q[1], -q[2], q[3]];
  const tx = 2 * (qy * z - qz * y), ty = 2 * (qz * x - qx * z), tz = 2 * (qx * y - qy * x);
  out[0] = x + qw * tx + qy * tz - qz * ty;
  out[1] = y + qw * ty + qz * tx - qx * tz;
  out[2] = z + qw * tz + qx * ty - qy * tx;
}

export const clamp = (v: number, a: number, b: number) => (v < a ? a : v > b ? b : v);
export const smooth = (t: number) => { const c = clamp(t, 0, 1); return c * c * (3 - 2 * c); };

/** 頂点を共有しない組へ分ける貪欲彩色。GPU で同じ色を並列に解くために使う */
export function greedyColor(items: Uint32Array, arity: number, nVerts: number): { order: Uint32Array; offsets: number[] } {
  const m = items.length / arity;
  const used: Uint32Array[] = [new Uint32Array(nVerts), new Uint32Array(nVerts), new Uint32Array(nVerts)];
  const color = new Uint8Array(m);
  let max = 0;
  for (let e = 0; e < m; e++) {
    let c = -1;
    for (let word = 0; word < 3 && c < 0; word++) {
      let mask = 0;
      for (let k = 0; k < arity; k++) mask |= used[word][items[e * arity + k]];
      const free = ~mask;
      if (free !== 0) c = word * 32 + 31 - Math.clz32(free & -free);
    }
    if (c < 0) c = 95;
    color[e] = c; if (c > max) max = c;
    for (let k = 0; k < arity; k++) used[c >> 5][items[e * arity + k]] |= 1 << (c & 31);
  }
  const counts = new Array(max + 2).fill(0);
  for (let e = 0; e < m; e++) counts[color[e] + 1]++;
  for (let c = 0; c <= max; c++) counts[c + 1] += counts[c];
  const offsets = [...counts];
  const order = new Uint32Array(m);
  const cur = [...counts];
  for (let e = 0; e < m; e++) order[cur[color[e]]++] = e;
  return { order, offsets };
}
