import { defaultCommon, defaultJelly, MESH_QUALITY, PRESETS, type QualityId } from '../src/physics/presets';
import type { CommonParams, JellyParams, ModeId, PresetId, WorldConfig } from '../src/physics/types';
import { World } from '../src/physics/world';

export interface Opts {
  q?: QualityId; a?: Partial<JellyParams>; b?: Partial<JellyParams>;
  common?: Partial<CommonParams>; exp?: Record<string, number>; pa?: PresetId; pb?: PresetId;
}
export function config(mode: ModeId, o: Opts = {}): WorldConfig {
  const pre = (p?: PresetId) => (p ? PRESETS[p].params : {});
  return {
    mode, common: { ...defaultCommon(), ...o.common }, exp: o.exp ?? {}, mesh: MESH_QUALITY[o.q ?? 'low'],
    jelly: [{ ...defaultJelly(0), ...pre(o.pa), ...o.a }, { ...defaultJelly(1), ...pre(o.pb), ...o.b }],
  };
}
export const make = (mode: ModeId, o: Opts = {}) => new World(config(mode, o));
export const run = (w: World, sec: number) => { w.step(Math.round(sec / w.h)); return w; };

export function com(w: World, id: 0 | 1): [number, number, number] {
  const b = w.bodies[id], c: [number, number, number] = [0, 0, 0];
  for (let i = 0; i < b.count; i++) for (let k = 0; k < 3; k++) c[k] += w.x[(b.offset + i) * 3 + k] * b.topo.massFrac[i];
  return c;
}
export function extentY(w: World, id: 0 | 1): number {
  const b = w.bodies[id]; let lo = 1e9, hi = -1e9;
  for (let i = 0; i < b.count; i++) { const y = w.x[(b.offset + i) * 3 + 1]; lo = Math.min(lo, y); hi = Math.max(hi, y); }
  return hi - lo;
}
export const finite = (w: World) => w.x.every(Number.isFinite) && w.v.every(Number.isFinite);
export const maxAbs = (a: Float32Array) => a.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
