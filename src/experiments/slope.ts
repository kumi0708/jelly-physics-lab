import { quatAxis, smooth } from '../physics/math';
import type { Experiment } from './types';

/** 斜面実験: 台を徐々に傾け、滑り出しと滑り方を比べる */
export const slope: Experiment = {
  id: 'slope', label: '斜面', short: '斜面',
  hint: '台がゆっくり傾きます。摩擦・硬さ・質量で、滑り出しと到達の差が出ます。',
  params: [{ key: 'grip', label: '台の表面', min: 0, max: 2, step: 1, default: 1, options: ['濡れ', '標準', '粗い'] }],
  actions: [{ id: 'restart', label: 'もう一度滑らせる', primary: true }],
  commons: ['tilt', 'gravity'], clothToggle: false,
  camera: { pos: [3.9, 2.9, 5.9], target: [0, 0.72, 0.1] },
  build(w) {
    w.addTable();
    const f = w.addFrame({ id: 'ramp', kind: 'box', pos: [0, 0.4, 0], half: [1.9, 0.06, 1.75], round: 0.02, visual: 'ramp' });
    w.frames[f].quat = quatAxis(1, 0, 0, 0);
    w.addFrame({ id: 'stopper', kind: 'box', pos: [0, 0.55, 1.7], half: [1.9, 0.2, 0.05], round: 0.02, visual: 'stopper' });
    w.placeJelly(0, [w.sideX(0), 0.47, -0.9]); w.placeJelly(1, [w.sideX(1), 0.47, -0.9]);
    w.state.ang = 0;
  },
  update(w, h) {
    const target = (w.common.tilt * Math.PI) / 180;
    const cur = w.state.ang;
    // 開始 0.5 秒後から一定の角速度で傾ける
    const rate = 0.28 * smooth((w.t - 0.5) / 0.4);
    w.state.ang = cur + Math.max(-rate * h, Math.min(rate * h, target - cur));
    const a = w.state.ang, r = w.frame('ramp'), s = w.frame('stopper');
    // 滑り出しを見る実験なので、台はほかの実験の台より滑りやすい板にする
    r.friction = [0.06, 0.25, 0.5][w.param('grip')];
    s.friction = 0.1;
    // 手前の端を支点にして奥が持ち上がる
    const y0 = 0.16, L = 1.75;
    r.quat = quatAxis(1, 0, 0, a);
    r.pos = [0, y0 + Math.sin(a) * L, L - Math.cos(a) * L];
    s.quat = quatAxis(1, 0, 0, a);
    const oy = 0.23, oz = L - 0.05;
    s.pos = [0, r.pos[1] + Math.cos(a) * oy - Math.sin(a) * oz, r.pos[2] + Math.sin(a) * oy + Math.cos(a) * oz];
  },
};
