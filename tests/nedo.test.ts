import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { buildGraph, forward, newHistory, parseWeights } from '../src/nedo/network';
import { toHalf } from '../src/engine/nedo';
import { tetGradient } from '../src/nedo/cpu';
import { tetInverse } from '../src/nedo/problem';

const file = readFileSync(new URL('../public/nedo/weights.bin', import.meta.url));
const W = parseWeights(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength) as ArrayBuffer);

describe('NeDO', () => {
  it('推論の結果が公式の PyTorch 実装と一致する', () => {
    const R = JSON.parse(readFileSync(new URL('./fixtures/nedo-parity.json', import.meta.url), 'utf8'));
    const comp = Uint32Array.from({ length: R.n }, (_, i) => (i < R.split ? 0 : 1)), G = buildGraph(R.n, R.edges, comp, 2), H = newHistory(R.n, 2, 1e-4);
    const pin = new Uint8Array(R.n); R.pinned.forEach((i: number) => (pin[i] = 1));
    for (const it of R.iterations) {
      const u = forward(W, G, Float32Array.from(it.g), pin, H), peak = Math.max(...it.u.map(Math.abs));
      for (let i = 0; i < u.length; i++) expect(Math.abs(u[i] - it.u[i]) / peak).toBeLessThan(1e-4);
      for (let i = 0; i < 6; i++) expect(Math.abs(H.logScale[i] - it.s[i])).toBeLessThan(1e-4);
    }
  });

  it('Stable Neo-Hookean の勾配がエネルギーの数値微分と一致する', () => {
    const rest = [0, 0, 0, 0.12, 0.01, 0, 0.02, 0.11, 0.01, 0.01, 0.02, 0.13], D = new Float64Array(9) as unknown as Float32Array; tetInverse(rest, [0, 1, 2, 3], D, 0);
    const x = rest.map((v, i) => v * 1.1 + 0.02 * Math.sin(i * 2.3)), idx = [0, 1, 2, 3], en = (q: number[]) => tetGradient(q, idx, 0, D, 0, 3e-4, 1 / 1.1, 20, 180, new Float64Array(12));
    const g = new Float64Array(12); tetGradient(x, idx, 0, D, 0, 3e-4, 1 / 1.1, 20, 180, g);
    for (let i = 0; i < 12; i++) { const a = [...x], b = [...x]; a[i] += 1e-6; b[i] -= 1e-6; expect(g[i]).toBeCloseTo((en(a) - en(b)) / 2e-6, 4); }
    const zero = new Float64Array(12); tetGradient(rest, idx, 0, D, 0, 3e-4, 1, 20, 180, zero); expect(Math.max(...zero.map(Math.abs))).toBeLessThan(1e-9);
  });

  it('重みを半精度へ正しく丸める', () => {
    const half = (b: number) => { const e = (b >> 10) & 31, m = b & 1023, v = e ? (1 + m / 1024) * 2 ** (e - 15) : m * 2 ** -24; return b & 0x8000 ? -v : v; };
    const raw = new Float32Array(file.buffer.slice(file.byteOffset, file.byteOffset + (file.byteLength & ~3))); expect(raw.length).toBeGreaterThan(113000);
    const h = toHalf(raw), out = Array.from(h, half); let worst = 0;
    for (let i = 0; i < raw.length; i++) worst = Math.max(worst, Math.abs(out[i] - raw[i]) / Math.max(Math.abs(raw[i]), 2 ** -14));
    expect(worst).toBeLessThan(2 ** -11 * 1.01);
    expect(Array.from(toHalf(Float32Array.of(0, 1, -2, 0.99999, 2 ** -24)), half)).toEqual([0, 1, -2, 1, 2 ** -24]);
  });
});
