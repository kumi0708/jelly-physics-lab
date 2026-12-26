/** 計数ソートで詰めた空間ハッシュ。毎回の構築は O(n)、割り当ては伸びたときだけ */
export class SpatialHash {
  private mask = 0;
  private start = new Int32Array(1);
  private items = new Int32Array(0);
  private keys = new Int32Array(0);
  private inv = 1;
  result = new Int32Array(1024);

  private key(x: number, y: number, z: number): number {
    return (Math.imul(x, 92837111) ^ Math.imul(y, 689287499) ^ Math.imul(z, 283923481)) & this.mask;
  }

  build(x: Float32Array, ids: ArrayLike<number>, count: number, cell: number): void {
    let size = 64;
    while (size < count * 2) size *= 2;
    if (size !== this.mask + 1) { this.mask = size - 1; this.start = new Int32Array(size + 1); } else this.start.fill(0);
    if (this.items.length < count) { this.items = new Int32Array(count); this.keys = new Int32Array(count); }
    this.inv = 1 / cell;
    const { start, items, keys, inv } = this;
    for (let k = 0; k < count; k++) {
      const i = ids[k] * 3;
      const h = this.key(Math.floor(x[i] * inv), Math.floor(x[i + 1] * inv), Math.floor(x[i + 2] * inv));
      keys[k] = h; start[h]++;
    }
    let s = 0;
    for (let h = 0; h <= this.mask; h++) { s += start[h]; start[h] = s; }
    start[this.mask + 1] = s;
    for (let k = count - 1; k >= 0; k--) items[--start[keys[k]]] = ids[k];
  }

  /** 半径 r (≤ セル幅) 以内の候補を result に入れ、件数を返す。距離の判定は呼び出し側で行う */
  query(px: number, py: number, pz: number, r: number): number {
    const { inv, start, items } = this;
    const x0 = Math.floor((px - r) * inv), x1 = Math.floor((px + r) * inv);
    const y0 = Math.floor((py - r) * inv), y1 = Math.floor((py + r) * inv);
    const z0 = Math.floor((pz - r) * inv), z1 = Math.floor((pz + r) * inv);
    let n = 0;
    for (let a = x0; a <= x1; a++) for (let b = y0; b <= y1; b++) for (let c = z0; c <= z1; c++) {
      const h = this.key(a, b, c);
      const e = start[h + 1];
      if (n + e - start[h] > this.result.length) {
        const g = new Int32Array((n + e - start[h]) * 2); g.set(this.result); this.result = g;
      }
      for (let k = start[h]; k < e; k++) this.result[n++] = items[k];
    }
    return n;
  }
}
