import type { ClothKind } from '../physics/types';
import type { Experiment } from './types';

/** 穴あき布・ネット実験: 枠に張った布へ押し付け、穴からのはみ出しを見る */
export const net: Experiment = {
  id: 'net', label: '穴・ネット', short: 'ネット',
  hint: '枠に張った穴あき布やネットに載せ、板で押します。やわらかい側ほど穴からふくらみ出ます。',
  params: [
    { key: 'kind', label: '張る素材', min: 0, max: 1, step: 1, default: 1, options: ['穴あき布', 'ネット'], rebuild: true },
    { key: 'press', label: '押し付ける力', min: 0, max: 60, step: 1, default: 22, unit: ' N' },
  ],
  actions: [{ id: 'press', label: '押す / 離す', primary: true }, { id: 'unpin', label: '固定を外す' }],
  commons: ['holeSize', 'clothStretch', 'clothFriction', 'gravity'], clothToggle: false,
  camera: { pos: [1.6, 0.95, 5.1], target: [0, 1.12, 0] },
  build(w) {
    w.addTable();
    const y = 1.35;
    const kind: ClothKind = w.param('kind') ? 'net' : 'holes';
    w.addFrame({ id: 'clothFrame', kind: 'anchor', pos: [0, y, 0], visual: 'hoop' });
    w.setCloth({ kind, width: 3.8, depth: 2.1, spacing: Math.min(0.09, w.cfg.mesh.clothSpacing * 0.85), holeSize: w.common.holeSize, center: [0, y, 0], framed: true }, true);
    w.placeJelly(0, [w.sideX(0), y + 0.05, 0]); w.placeJelly(1, [w.sideX(1), y + 0.05, 0]);
    for (const b of [0, 1]) {
      const x = w.sideX(b);
      w.addFrame({ id: `press${b}`, kind: 'cyl', pos: [x, 3.1, 0], half: [Math.min(0.72, Math.abs(x) - 0.03), 0.04, 0], round: 0.02, friction: 0.6, restitution: 0, mask: 3, dyn: -2, mass: 0.12, drag: 7, yMin: 0.9, yMax: 3.1, visual: 'plate' });
    }
    w.state.press = 1;
  },
  update(w) {
    const on = w.state.press && w.t > 1.1 && w.param('press') > 0;
    for (const b of [0, 1]) {
      const f = w.frame(`press${b}`);
      f.acc = on ? -w.param('press') / f.mass : 26;
      f.drag = on ? 14 : 6;
    }
  },
  action(w, name) { if (name === 'press') w.state.press = w.state.press ? 0 : 1; },
};
