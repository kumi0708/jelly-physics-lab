import { describe, expect, it } from 'vitest';
import { buildCloth } from '../src/physics/cloth';
import { BIND_K, buildJellyTopology, buildVisualMesh, tetVolume } from '../src/physics/jellyMesh';
import { greedyColor } from '../src/physics/math';
import type { ShapeId } from '../src/physics/types';

const shapes: ShapeId[] = ['mold', 'pudding', 'dome', 'block'];

describe('四面体メッシュ', () => {
  it.each(shapes)('%s: 全四面体が正の体積を持ち、表面が閉じている', (s) => {
    const t = buildJellyTopology(s, 4, 6);
    for (let i = 0; i < t.tetVol.length; i++) expect(tetVolume(t.rest, t.tets, i)).toBeGreaterThan(0);
    // 閉曲面: 各辺がちょうど 2 枚の三角形に共有され、向きが逆
    const e = new Map<string, number>();
    for (let i = 0; i < t.surfTris.length; i += 3) for (let k = 0; k < 3; k++) {
      const key = `${t.surfTris[i + k]},${t.surfTris[i + ((k + 1) % 3)]}`;
      e.set(key, (e.get(key) ?? 0) + 1);
    }
    for (const [k, n] of e) { expect(n).toBe(1); expect(e.has(k.split(',').reverse().join(','))).toBe(true); }
    // 発散定理で求めた表面の体積が四面体の合計と一致 = 法線が外向き
    let v = 0; const p = t.rest;
    for (let i = 0; i < t.surfTris.length; i += 3) {
      const [a, b, c] = [t.surfTris[i] * 3, t.surfTris[i + 1] * 3, t.surfTris[i + 2] * 3];
      v += (p[a] * (p[b + 1] * p[c + 2] - p[b + 2] * p[c + 1]) + p[a + 1] * (p[b + 2] * p[c] - p[b] * p[c + 2]) + p[a + 2] * (p[b] * p[c + 1] - p[b + 1] * p[c])) / 6;
    }
    expect(v).toBeCloseTo(t.volume, 4);
    expect(t.massFrac.reduce((a, b) => a + b)).toBeCloseTo(1, 5);
  });

  it('MLS 結合はアフィン変形を正確に再現する', () => {
    const t = buildJellyTopology('mold', 4, 6), m = buildVisualMesh(t, 48, 24);
    const f = (x: number, y: number, z: number) => [1.3 * x + 0.2 * y + 0.1, 0.8 * y - 0.3 * z + 2, 0.4 * x + 1.1 * z];
    let err = 0;
    for (let v = 0; v < m.vertexCount; v++) {
      const s = [0, 0, 0];
      for (let k = 0; k < m.bindK; k++) {
        const i = m.bindIdx[v * m.bindK + k] * 3, w = m.bindW[v * m.bindK + k];
        f(t.rest[i], t.rest[i + 1], t.rest[i + 2]).forEach((q, c) => (s[c] += q * w));
      }
      f(m.rest[v * 3], m.rest[v * 3 + 1], m.rest[v * 3 + 2]).forEach((q, c) => (err = Math.max(err, Math.abs(q - s[c]))));
    }
    expect(err).toBeLessThan(2e-3);
  });

  it('彩色した同じ色の拘束は粒子を共有しない', () => {
    const t = buildJellyTopology('dome', 4, 6);
    for (const [items, n] of [[t.edges, 2], [t.tets, 4]] as const) {
      const { order, offsets } = greedyColor(items, n, t.nodeCount);
      expect(new Set(order).size).toBe(items.length / n);
      for (let c = 0; c < offsets.length - 1; c++) {
        const seen = new Set<number>();
        for (let k = offsets[c]; k < offsets[c + 1]; k++) for (let q = 0; q < n; q++) {
          const v = items[order[k] * n + q]; expect(seen.has(v)).toBe(false); seen.add(v);
        }
      }
    }
  });
});

describe('布', () => {
  const spec = { width: 3, depth: 2, spacing: 0.08, holeSize: 0.45, center: [0, 1, 0] as [number, number, number], framed: true };
  it('穴あき布は中に粒子も三角形も持たない', () => {
    const area = (c: ReturnType<typeof buildCloth>) => {
      let s = 0;
      for (let i = 0; i < c.tris.length; i += 3) {
        const [a, b, d] = [c.tris[i] * 3, c.tris[i + 1] * 3, c.tris[i + 2] * 3];
        s += Math.abs((c.rest[b] - c.rest[a]) * (c.rest[d + 2] - c.rest[a + 2]) - (c.rest[d] - c.rest[a]) * (c.rest[b + 2] - c.rest[a + 2])) / 2;
      }
      return s;
    };
    const full = buildCloth({ ...spec, kind: 'sheet' }), h = buildCloth({ ...spec, kind: 'holes' });
    expect(area(full)).toBeCloseTo(6, 2);
    expect(h.count).toBeLessThan(full.count);
    expect(area(h)).toBeLessThan(6 * 0.8);
    expect(Math.min(...h.edgeLen)).toBeGreaterThan(0.01);
  });
  it('ネットは穴の大きさに応じて目の数が変わる', () => {
    const a = buildCloth({ ...spec, kind: 'net', holeSize: 0.3 }), b = buildCloth({ ...spec, kind: 'net', holeSize: 0.6 });
    expect(a.strands.length).toBeGreaterThan(b.strands.length * 1.5);
  });
});

describe('描画表面の結び付け', () => {
  for (const shape of ['mold', 'pudding', 'dome', 'block'] as const) it(`${shape}: 重みが外挿で暴れない (表面のトゲの再発防止)`, () => {
    for (const [r, l, u, v] of [[3, 5, 72, 30], [4, 6, 96, 40], [5, 7, 144, 56], [6, 9, 192, 76]]) {
      const m = buildVisualMesh(buildJellyTopology(shape, r, l), u, v); let worst = 0;
      for (let i = 0; i < m.vertexCount; i++) { let s = 0; for (let k = 0; k < BIND_K; k++) s += Math.abs(m.bindW[i * BIND_K + k]); worst = Math.max(worst, s); }
      expect(worst).toBeLessThan(3.5);
    }
  });
});
