import type { Experiment } from './types';

/** 引っ張り実験: 底を固定し、上面を同じ力で引き上げる */
export const pull: Experiment = {
  id: 'pull', label: '引っ張り', short: '引張',
  hint: '底を固定して、上面を同じ力で引き上げます。離したあとに残る伸びが塑性変形です。',
  params: [
    { key: 'force', label: '引く力', min: 5, max: 140, step: 1, default: 38, unit: ' N' },
    { key: 'hold', label: '引く時間', min: 0.5, max: 5, step: 0.1, default: 2.2, unit: ' s' },
  ],
  actions: [{ id: 'restart', label: 'もう一度引く', primary: true }, { id: 'let', label: '離す' }],
  commons: ['gravity'], clothToggle: false,
  camera: { pos: [0.7, 1.7, 5.7], target: [0, 1.02, 0] },
  build(w) {
    w.addTable();
    const base = w.addFrame({ id: 'base', kind: 'box', pos: [0, 0.08, 0], half: [1.9, 0.08, 0.9], round: 0.03, visual: 'base' });
    for (const b of [0, 1] as const) {
      const x = b ? 0.95 : -0.95, s = w.jelly[b].size, top = 0.16 + w.bodies[b].topo.height * s;
      w.placeJelly(b, [x, 0.16, 0]);
      w.attachNodes({ body: b, nodes: 'bottomCap', frame: base, k: 3e4 });
      const f = w.addFrame({ id: `clamp${b}`, kind: 'cyl', pos: [x, top + 0.02, 0], half: [0.4 * s, 0.035, 0], round: 0.02, collide: false, mask: 3, dyn: -2, mass: 0.12, drag: 5, yMin: 0.3, yMax: 2.75, visual: 'clamp' });
      w.attachNodes({ body: b, nodes: 'topCap', frame: f, k: 3e4 });
    }
    w.state.start = 0.7; w.state.let = 0;
  },
  update(w) {
    const dt = w.t - w.state.start;
    if (dt > w.param('hold')) w.state.let = 1;
    const load = Math.min(1, Math.max(0, dt / 0.5));
    for (const b of [0, 1]) {
      const f = w.frame(`clamp${b}`);
      f.attachOn = !w.state.let;
      f.acc = w.state.let ? 90 : (w.param('force') * load) / f.mass;
      f.drag = w.state.let ? 6 : 9;
    }
  },
  action(w, name) { if (name === 'let') w.state.let = 1; },
};
