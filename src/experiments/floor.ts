import type { Experiment } from './types';

/** 床面実験: 重力によるたわみと揺れの収まり方を比べる */
export const floor: Experiment = {
  id: 'floor', label: '床面', short: '床',
  hint: '同じ台に置いて、自重でのたわみと揺れの収まり方を比べます。',
  params: [], actions: [{ id: 'shake', label: 'ゆらす', primary: true }],
  commons: ['gravity'], clothToggle: true,
  camera: { pos: [0, 1.75, 5.2], target: [0, 0.42, 0] },
  build(w) {
    w.addTable();
    w.placeJelly(0, [w.sideX(0), 0.12, 0]); w.placeJelly(1, [w.sideX(1), 0.12, 0]);
    w.setSheet(1.3, false);
  },
};
