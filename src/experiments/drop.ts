import type { Experiment } from './types';

/** 落下実験: 同じ、または別々の高さから落とす */
export const drop: Experiment = {
  id: 'drop', label: '落下', short: '落下',
  hint: '高さを決めて同時に放します。つぶれ、跳ね返り、その後の震えを比べます。',
  params: [
    { key: 'ha', label: '左の高さ', min: 0.2, max: 3, step: 0.05, default: 1.7, rebuild: true },
    { key: 'hb', label: '右の高さ', min: 0.2, max: 3, step: 0.05, default: 1.7, rebuild: true },
    { key: 'spin', label: '傾けて落とす', min: 0, max: 1, step: 1, default: 0, options: ['まっすぐ', '斜め'], rebuild: true },
  ],
  actions: [{ id: 'restart', label: '落とす', primary: true }],
  commons: ['gravity'], clothToggle: true,
  camera: { pos: [0, 1.96, 7.56], target: [0, 1.22, 0] },
  build(w) {
    w.addTable();
    for (const b of [0, 1] as const) {
      const p: [number, number, number] = [b ? 0.98 : -0.98, w.param(b ? 'hb' : 'ha'), 0];
      w.placeJelly(b, p);
      const f = w.addFrame({ id: `hold${b}`, kind: 'anchor', pos: [p[0], p[1] + 0.4, 0] });
      w.attachNodes({ body: b, nodes: 'all', frame: f, k: 1e4 });
    }
    w.setCloth({ kind: 'sheet', width: 3.7, depth: 2.7, spacing: w.cfg.mesh.clothSpacing, holeSize: 0, center: [0, 1.3, 0], framed: false }, false);
  },
  update(w) {
    for (const b of [0, 1]) {
      const f = w.frame(`hold${b}`);
      f.attachOn = w.t < 0.6;
      if (w.param('spin') && w.t < 0.6) {
        const a = Math.min(1, w.t / 0.45) * 0.6 * (b ? -1 : 1);
        f.quat = [0, 0, Math.sin(a / 2), Math.cos(a / 2)];
      }
    }
  },
};
