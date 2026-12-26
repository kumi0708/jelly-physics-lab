// 物理の調整用: 各モードを回して主要な値を表示する
import { World } from '../src/physics/world';
import { Metrics } from '../src/physics/metrics';
import { MODE_ORDER } from '../src/experiments';
import { defaultCommon, defaultJelly, MESH_QUALITY, PRESETS, type QualityId } from '../src/physics/presets';
import type { ModeId, PresetId } from '../src/physics/types';
const q = (process.argv[2] ?? 'medium') as QualityId;
const modes = process.argv[3] ? (process.argv[3].split(',') as ModeId[]) : MODE_ORDER;
const presets = process.argv[4]?.split(',') as PresetId[] | undefined;
for (const mode of modes) {
  const jelly: any = [defaultJelly(0), defaultJelly(1)];
  presets?.forEach((p, i) => (jelly[i] = { ...jelly[i], ...PRESETS[p].params, preset: p }));
  const w = new World({ mode, jelly, common: defaultCommon(), exp: {}, mesh: MESH_QUALITY[q] });
  const m = new Metrics();
  const N = MESH_QUALITY[q].substeps;
  let ms = 0; const f = (n: number) => n.toFixed(1).padStart(6);
  let minV = [999, 999], maxS = [0, 0];
  if (!process.env.BRIEF) console.log(`== ${mode} n=${w.n} con=${w.constraintCount} colors=${w.edgeColors.length - 1}/${w.clothEdgeColors.length}/${w.tetColors.length - 1}`);
  for (let fr = 0; fr < 300; fr++) {
    const a = performance.now(); w.step(N); ms += performance.now() - a;
    m.update(w, w.contacts.hits);
    m.now.forEach((k, i) => { minV[i] = Math.min(minV[i], k.volume); maxS[i] = Math.max(maxS[i], k.stretch); });
    if ((process.env.BRIEF ? [80, 299] : [20, 60, 90, 120, 180, 299]).includes(fr)) console.log((fr / 60).toFixed(2), m.now.map((k) => `d${f(k.deform)} v${f(k.volume)} s${f(k.stretch)} y${k.com[1].toFixed(2)} x${k.com[0].toFixed(2)} z${k.com[2].toFixed(2)} sp${k.speed.toFixed(2)} a${f(k.amplitude)} i${k.impacts}`).join(' | '), 'hits', Array.from(w.contacts.hits).join(','));
  }
  console.log(`  ${mode} ms/frame ${(ms / 300).toFixed(2)} minVol ${minV.map(f)} maxStretch ${maxS.map(f)} rec ${w.recoveries}`);
}
