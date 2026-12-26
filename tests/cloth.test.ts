import { describe, expect, it } from 'vitest';
import { com, extentY, finite, make, run } from './helpers';

describe('布とゼリーの双方向干渉', () => {
  const soft = { hardness: 12, elasticity: 40 };

  it('ゼリーが布を支え、布は台まで落ちない', () => {
    const w = run(make('cloth'), 2.5), c = w.cloth!;
    let hi = 0; for (let i = 0; i < c.count; i++) hi = Math.max(hi, w.x[(i + w.clothOffset) * 3 + 1]);
    expect(hi).toBeGreaterThan(0.7);
    expect(w.contacts.hits[3]).toBeGreaterThan(5); expect(w.contacts.hits[4]).toBeGreaterThan(5);
  });

  it('重い布はゼリーをつぶす (布 → ゼリー)', () => {
    const h = (clothWeight: number) => { const w = run(make('cloth', { a: soft, b: soft, common: { clothWeight } }), 2.5); return extentY(w, 0); };
    expect(h(0.3) - h(5)).toBeGreaterThan(0.02);
  });

  it('布を引っ張るとゼリーも動く', () => {
    const w = run(make('cloth', { a: { friction: 1.2 }, b: { friction: 1.2 }, common: { clothFriction: 1.2 } }), 1.6);
    const x0 = com(w, 0)[0], c = w.cloth!;
    const ids = c.border.filter((i) => c.rest[i * 3] < -c.spec.width / 2 + 0.05).map((i) => i + w.clothOffset);
    const p = [0, 0, 0]; ids.forEach((i) => { for (let k = 0; k < 3; k++) p[k] += w.x[i * 3 + k] / ids.length; });
    w.apply({ type: 'grab', slot: 0, particles: ids, x: p[0], y: p[1], z: p[2] });
    for (let i = 0; i < 60; i++) { w.apply({ type: 'moveGrab', slot: 0, x: p[0] - i * 0.03, y: p[1] + 0.25, z: p[2] }); run(w, 1 / 60); }
    expect(x0 - com(w, 0)[0]).toBeGreaterThan(0.05);
  });

  it('ゼリーをゆらしても、上の布はずれない', () => {
    const w = run(make('cloth'), 1.5), c = w.cloth!, on: [number, 0 | 1][] = [];
    for (const b of [0, 1] as const) { const m = com(w, b); for (let i = 0; i < c.count; i++) { const k = (i + w.clothOffset) * 3; if (Math.hypot(w.x[k] - m[0], w.x[k + 2] - m[2]) < 0.3) on.push([k, b]); } }
    const rel = () => { const m = [com(w, 0), com(w, 1)]; return on.map(([k, b]) => [w.x[k] - m[b][0], w.x[k + 2] - m[b][2]]); };
    const a = rel(); w.apply({ type: 'action', name: 'shake' }); run(w, 1.5); const z = rel();
    expect(on.length).toBeGreaterThan(10);
    expect(a.reduce((s, q, i) => s + Math.hypot(q[0] - z[i][0], q[1] - z[i][1]), 0) / on.length).toBeLessThan(0.05);
  });

  it('布越しに押すとゼリーがへこむ', () => {
    const w = run(make('cloth', { a: soft }), 2), y0 = extentY(w, 0);
    const [x, , z] = com(w, 0);
    // アプリと同じく、指の真下にある布の表面を押す
    let y = 0; for (let i = 0; i < w.cloth!.count; i++) { const k = (i + w.clothOffset) * 3; if (Math.hypot(w.x[k] - x, w.x[k + 2] - z) < 0.15) y = Math.max(y, w.x[k + 1]); }
    w.apply({ type: 'poke', slot: 0, x, y, z, dx: 0, dy: -1, dz: 0 });
    let lo = y0; for (let i = 0; i < 20; i++) { run(w, 1 / 60); const b = w.bodies[0]; const top = b.topo.topCap.map((k) => w.x[(b.offset + k) * 3 + 1]); lo = Math.min(lo, Math.min(...top)); }
    expect(lo).toBeLessThan(y0 - 0.03);
    expect(finite(w)).toBe(true);
  });

  it('布は取り外せて、またかけられる', () => {
    const w = run(make('cloth'), 1);
    w.apply({ type: 'cloth', on: false }); run(w, 2);
    expect(w.clothActive).toBe(false);
    w.apply({ type: 'cloth', on: true }); run(w, 1);
    expect(w.clothActive).toBe(true); expect(finite(w)).toBe(true);
  });
});

describe('ネット・穴あき布', () => {
  it.each([[0], [1]])('種類 %i: 2 個を載せて支え、やわらかい側が大きく変形する', (kind) => {
    const w = run(make('net', { a: { hardness: 15 }, b: { hardness: 85 }, exp: { kind, press: 15 } }), 3);
    expect(com(w, 0)[1]).toBeGreaterThan(0.8); expect(com(w, 1)[1]).toBeGreaterThan(0.8);
    expect(w.contacts.hits[3]).toBeGreaterThan(3); expect(w.contacts.hits[4]).toBeGreaterThan(3);
    expect(Math.abs(extentY(w, 0) - 0.77)).toBeGreaterThan(Math.abs(extentY(w, 1) - 0.77));
  });
  it('固定を外すと台へ落ちる', () => {
    const w = run(make('net', { exp: { press: 0 } }), 1);
    w.apply({ type: 'unpin', on: true }); run(w, 1.5);
    expect(com(w, 0)[1]).toBeLessThan(0.8);
  });
});
