import type { Command, WorldConfig } from '../physics/types';
import { World } from '../physics/world';
import { FRAME_STRIDE, packFrames } from './types';

export type ToWorker =
  | { type: 'init'; gen: number; cfg: WorldConfig }
  | { type: 'step'; gen: number; n: number; cmds: Command[]; x?: Float32Array; v?: Float32Array; f?: Float32Array };

export interface FromWorker {
  gen: number; x: Float32Array; v: Float32Array; f: Float32Array; hits: Float32Array;
  t: number; sub: number; clothActive: boolean; clothLift: number; ms: number; n: number; contacts: number; recoveries: number;
}

let world: World | null = null;
let gen = -1;
const post = (m: FromWorker, tr: Transferable[]) => (self as unknown as Worker).postMessage(m, tr);

self.onmessage = (e: MessageEvent<ToWorker>) => {
  const m = e.data;
  if (m.type === 'init') { world = new World(m.cfg); gen = m.gen; return; }
  if (!world || m.gen !== gen) return;
  for (const c of m.cmds) world.apply(c);
  const t0 = performance.now();
  if (m.n > 0) world.step(m.n);
  const ms = performance.now() - t0;
  // バッファは往復で使い回し、毎フレームの割り当てを避ける
  const x = m.x ?? new Float32Array(world.x.length), v = m.v ?? new Float32Array(world.v.length), f = m.f ?? new Float32Array(world.frames.length * FRAME_STRIDE);
  x.set(world.x); v.set(world.v); packFrames(world, f);
  post({
    gen, x, v, f, hits: world.contacts.hits, t: world.t, sub: world.sub, clothActive: world.clothActive, clothLift: world.clothLift,
    ms, n: m.n, contacts: world.contacts.count, recoveries: world.recoveries,
  }, [x.buffer, v.buffer, f.buffer]);
};
