import { describe, expect, it } from 'vitest';
import { MODE_ORDER } from '../src/experiments';
import { PRESETS } from '../src/physics/presets';
import type { PresetId } from '../src/physics/types';
import { com, finite, make, maxAbs, run } from './helpers';

const lo = { size: 0.7, mass: 0.3, hardness: 0, elasticity: 0, viscosity: 0, damping: 0, plasticity: 100, friction: 0, restitution: 1 };
const hi = { size: 1.3, mass: 3, hardness: 100, elasticity: 100, viscosity: 100, damping: 100, plasticity: 0, friction: 1.5, restitution: 1 };

describe('全実験モード', () => {
  it.each(MODE_ORDER)('%s: 既定値で 4 秒動く', (mode) => {
    const w = make(mode); for (const a of [...w.exp.actions, { id: 'shake' }]) { w.apply({ type: 'action', name: a.id }); run(w, 0.8); }
    run(w, 1.5);
    expect(finite(w)).toBe(true); expect(w.recoveries).toBe(0); expect(maxAbs(w.x)).toBeLessThan(8);
    for (const b of [0, 1] as const) expect(com(w, b)[1]).toBeGreaterThan(0.1);
  });

  it.each(MODE_ORDER)('%s: 極端なパラメータでも発散しない', (mode) => {
    const max: Record<string, number> = {};
    make(mode).exp.params.forEach((p) => { if (!p.options) max[p.key] = p.max; });
    const w = make(mode, { a: lo, b: hi, exp: max, common: { gravity: 3, vibFreq: 12, vibAmp: 0.2, vibDir: 3, tilt: 45, clothStretch: 100, clothStiffness: 0, clothWeight: 5 } });
    run(w, 2.5);
    expect(finite(w)).toBe(true); expect(maxAbs(w.x)).toBeLessThan(12);
    expect(w.recoveries).toBe(0);
  });
});

describe('再現性', () => {
  it.each(['cloth', 'collide', 'compress'] as const)('%s: 同じ設定なら 1 ビットも違わない', (mode) => {
    const a = run(make(mode), 1.2), b = make(mode);
    // ステップの刻み方 (フレームレート) を変えても結果は同じ
    const n = Math.round(1.2 / b.h); for (let i = 0; i < n; i += 3) b.step(Math.min(3, n - i));
    expect(b.sub).toBe(a.sub); expect(Buffer.from(b.x.buffer).equals(Buffer.from(a.x.buffer))).toBe(true);
  });
});

describe('プリセット', () => {
  it.each(Object.keys(PRESETS) as PresetId[])('%s: 見た目以外の物性も切り替わり、安定する', (p) => {
    const w = run(make('drop', { pa: p, pb: 'fruit' }), 2.5);
    expect(finite(w)).toBe(true); expect(w.recoveries).toBe(0);
    if (p !== 'fruit') expect(w.mats[0].alpha).not.toBe(w.mats[1].alpha);
  });
});

describe('復旧と操作', () => {
  it('NaN が混入したら、その物体だけ初期配置へ戻す', () => {
    const w = run(make('floor'), 0.5); w.x[5] = NaN; w.step(1);
    expect(w.recoveries).toBe(1); run(w, 0.5); expect(finite(w)).toBe(true);
  });
  it('左右を別々につかんで動かせる', () => {
    const w = run(make('floor'), 0.6);
    const top = (b: 0 | 1) => w.bodies[b].topo.topCap.map((i) => i + w.bodies[b].offset);
    const c0 = com(w, 0), c1 = com(w, 1);
    w.apply({ type: 'grab', slot: 0, particles: top(0), x: c0[0], y: c0[1], z: c0[2] });
    w.apply({ type: 'moveGrab', slot: 0, x: c0[0], y: c0[1] + 1, z: c0[2] }); run(w, 0.6);
    expect(com(w, 0)[1]).toBeGreaterThan(c0[1] + 0.3); expect(Math.abs(com(w, 1)[1] - c1[1])).toBeLessThan(0.02);
    w.apply({ type: 'grab', slot: 1, particles: top(1), x: c1[0], y: c1[1], z: c1[2] });
    w.apply({ type: 'moveGrab', slot: 1, x: c1[0], y: c1[1] + 1, z: c1[2] }); run(w, 0.6);
    expect(com(w, 1)[1]).toBeGreaterThan(c1[1] + 0.3);
    w.apply({ type: 'release', slot: 0 }); w.apply({ type: 'release', slot: 1 }); run(w, 1.5);
    expect(com(w, 0)[1]).toBeLessThan(0.6); expect(finite(w)).toBe(true);
  });
});
