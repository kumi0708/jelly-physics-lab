import type { Experiment } from './types';

/** 布をかぶせる実験: 1 枚の布で 2 個を同時に覆う */
export const cloth: Experiment = {
  id: 'cloth', label: '布をかぶせる', short: '布',
  hint: '1枚の布で2個を覆います。布ごと押したり、布を引いてゼリーを動かしたりできます。',
  params: [], actions: [{ id: 'shake', label: 'ゆらす', primary: true }],
  commons: ['clothStiffness', 'clothStretch', 'clothFriction', 'clothWeight', 'gravity'], clothToggle: true,
  camera: { pos: [0, 2.35, 4.9], target: [0, 0.4, 0] },
  build(w) {
    w.addTable();
    w.placeJelly(0, [-0.94, 0, 0]); w.placeJelly(1, [0.94, 0, 0]);
    w.setCloth({ kind: 'sheet', width: 3.9, depth: 2.9, spacing: w.cfg.mesh.clothSpacing, holeSize: 0, center: [0, 1.3, 0], framed: false }, true);
  },
};
