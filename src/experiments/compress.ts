import type { Experiment } from './types';

/** 圧縮実験: 左右へ同じ力の透明プレートを載せ、変形量と復元の速さを比べる */
export const compress: Experiment = {
  id: 'compress', label: '圧縮', short: '圧縮',
  hint: '透明プレートが左右を同じ力で押し、同時に離れます。つぶれ方と戻る速さを比べます。',
  params: [
    { key: 'force', label: '圧力', min: 5, max: 160, step: 1, default: 55, unit: ' N' },
    { key: 'hold', label: '押す時間', min: 0.5, max: 5, step: 0.1, default: 2, unit: ' s' },
  ],
  actions: [{ id: 'press', label: '押す', primary: true }, { id: 'lift', label: '離す' }],
  commons: ['gravity'], clothToggle: false,
  camera: { pos: [0.9, 1.35, 5.3], target: [0, 0.66, 0] },
  build(w) {
    w.addTable();
    w.addFrame({ id: 'base', kind: 'box', pos: [0, 0.12, 0], half: [1.95, 0.05, 0.95], round: 0.02, visual: 'glass', friction: 1 });
    for (const b of [0, 1] as const) {
      const x = w.sideX(b, 0.8), r = Math.abs(x) - 0.03;
      w.placeJelly(b, [x, 0.17, 0]);
      w.addFrame({ id: `press${b}`, kind: 'box', pos: [x, 1.9, 0], half: [r, 0.045, 0.88], round: 0.02, friction: 0.9, restitution: 0, mask: 3, dyn: -2, mass: 0.2, drag: 5, yMin: 0.36, yMax: 1.9, visual: 'press' });
    }
    w.state.start = 0.7;
  },
  update(w) {
    const dt = w.t - w.state.start, on = dt > 0 && dt < w.param('hold');
    // 0.35 秒かけて荷重を立ち上げる
    const load = Math.min(1, Math.max(0, dt / 0.35));
    for (const b of [0, 1]) {
      const f = w.frame(`press${b}`);
      f.acc = on ? -(w.param('force') * load + 2) / f.mass : 70;
      f.drag = on ? 12 : 5;
    }
  },
  action(w, name) { w.state.start = name === 'press' ? w.t : -100; },
};
