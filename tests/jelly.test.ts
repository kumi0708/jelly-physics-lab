import { describe, expect, it } from 'vitest';
import { Metrics } from '../src/physics/metrics';
import type { JellyParams } from '../src/physics/types';
import { com, extentY, finite, make, run } from './helpers';

const same: Partial<JellyParams> = { shape: 'pudding', hardness: 40, elasticity: 50, viscosity: 24, damping: 14, friction: 0.5, restitution: 0.2, plasticity: 0, mass: 1 };

describe('ソフトボディ', () => {
  it('静置しても体積をほぼ保つ', () => {
    const w = run(make('floor'), 3), m = new Metrics();
    m.update(w, w.contacts.hits);
    for (const k of m.now) { expect(k.volume).toBeGreaterThan(97); expect(k.volume).toBeLessThan(101); expect(k.speed).toBeLessThan(0.1); }
  });

  it('同じ物性なら左右は同じようにたわむ', () => {
    const w = run(make('floor', { a: same, b: same }), 2);
    expect(Math.abs(extentY(w, 0) - extentY(w, 1))).toBeLessThan(0.004);
  });

  it('片方の硬さを変えると、その側だけたわみが変わる', () => {
    const ref = run(make('floor', { a: same, b: same }), 2), w = run(make('floor', { a: { ...same, hardness: 5 }, b: same }), 2);
    expect(extentY(ref, 0) - extentY(w, 0)).toBeGreaterThan(0.03);
    expect(Math.abs(extentY(ref, 1) - extentY(w, 1))).toBeLessThan(0.002);
  });

  it('実行中の変更も指定した側だけに届く', () => {
    const w = run(make('floor', { a: same, b: same }), 1), ref = run(make('floor', { a: same, b: same }), 2.5);
    const before = extentY(w, 0);
    w.apply({ type: 'jelly', body: 0, params: { ...w.jelly[0], mass: 3, size: 1.2 } });
    run(w, 1.5);
    expect(extentY(w, 0)).toBeGreaterThan(before * 1.05);
    expect(Math.abs(extentY(w, 1) - extentY(ref, 1))).toBeLessThan(0.001);
  });

  it('粘性を上げると揺れが早く収まる', () => {
    const energy = (visc: number) => {
      const w = run(make('floor', { a: { ...same, viscosity: visc, damping: 0 }, b: same }), 0.5);
      w.apply({ type: 'action', name: 'shake' }); run(w, 1);
      const b = w.bodies[0]; let e = 0;
      for (let i = b.offset * 3; i < (b.offset + b.count) * 3; i++) e += w.v[i] ** 2;
      return e;
    };
    expect(energy(80)).toBeLessThan(energy(2) * 0.5);
  });

  it('反発係数が高いほど高く跳ね返る', () => {
    const peak = (e: number) => {
      const w = make('drop', { a: { ...same, restitution: e } }); run(w, 1.1);
      let hi = 0; for (let i = 0; i < 60; i++) { run(w, 1 / 60); hi = Math.max(hi, com(w, 0)[1]); }
      return hi;
    };
    expect(peak(0.9)).toBeGreaterThan(peak(0) + 0.1);
  });

  it('塑性があると引っ張ったあとに伸びが残る', () => {
    const left = (pl: number) => {
      const w = run(make('pull', { a: { ...same, plasticity: pl }, exp: { force: 60, hold: 1.5 } }), 5);
      return Math.max(...w.edgeL.map((l, e) => (w.edgeMat[e] === 0 ? l / w.edgeL0[e] : 1)));
    };
    expect(left(0)).toBeCloseTo(1, 5);
    expect(left(70)).toBeGreaterThan(1.08);
  });

  it('摩擦が大きい側は斜面を滑りにくい', () => {
    const w = run(make('slope', { a: { ...same, friction: 1.2 }, b: { ...same, friction: 0.1 }, common: { tilt: 22 } }), 3.2);
    expect(com(w, 1)[2]).toBeGreaterThan(com(w, 0)[2] + 0.5);
  });
});

describe('ゼリーどうしの衝突', () => {
  it('運動量を交換し、すり抜けない', () => {
    const w = make('collide', { a: same, b: same, exp: { speed: 5 } });
    let hit = 0, order = true;
    for (let i = 0; i < 90; i++) { run(w, 1 / 60); hit = Math.max(hit, w.contacts.hits[0]); order &&= com(w, 0)[0] < com(w, 1)[0]; }
    expect(hit).toBeGreaterThan(3); expect(order).toBe(true);
    expect(finite(w)).toBe(true);
  });
  it('重い側は軽い側より押し戻されにくい', () => {
    const w = make('collide', { a: { ...same, mass: 3 }, b: { ...same, mass: 0.5 }, exp: { speed: 4 } });
    run(w, 1.4);
    expect(com(w, 0)[0] + com(w, 1)[0]).toBeGreaterThan(0.5);
  });
});
