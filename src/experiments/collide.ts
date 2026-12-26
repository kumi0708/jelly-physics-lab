import type { Experiment } from './types';

/** 衝突実験: 速度・角度・ずれを変えて正面からぶつける */
export const collide: Experiment = {
  id: 'collide', label: '衝突', short: '衝突',
  hint: '滑りやすいトレーの上で、互いに向けて打ち出します。質量差と弾性差が跳ね返りに出ます。',
  params: [
    { key: 'speed', label: '衝突速度', min: 1, max: 8, step: 0.1, default: 4.2 },
    { key: 'angle', label: '衝突角度', min: -40, max: 40, step: 1, default: 0, unit: '°' },
    { key: 'offset', label: '中心のずれ', min: 0, max: 0.8, step: 0.02, default: 0 },
  ],
  actions: [{ id: 'restart', label: 'ぶつける', primary: true }],
  commons: ['gravity'], clothToggle: false,
  camera: { pos: [0, 2.5, 4.9], target: [0, 0.35, 0] },
  build(w) {
    w.addTable();
    w.addFrame({ id: 'tray', kind: 'box', pos: [0, -0.44, 0], half: [2.95, 0.5, 1.45], round: 0.03, friction: 0.017, visual: 'tray' });
    const o = w.param('offset') / 2, a = (w.param('angle') * Math.PI) / 180;
    const x = 2.0, y = 0.06;
    // 斜め衝突でも原点付近で出会うよう、開始位置を進行方向の後ろへずらす
    w.placeJelly(0, [-x * Math.cos(a), y, -o - x * Math.sin(a) * 0.5]);
    w.placeJelly(1, [x * Math.cos(a), y, o - x * Math.sin(a) * 0.5]);
    w.state.fired = 0;
  },
  update(w) {
    if (w.state.fired || w.t < 0.35) return;
    w.state.fired = 1;
    const s = w.param('speed'), a = (w.param('angle') * Math.PI) / 180;
    w.bodies.forEach((b, id) => {
      for (let i = 0; i < b.count; i++) {
        const k = (b.offset + i) * 3;
        w.v[k] += (id ? -1 : 1) * s * Math.cos(a); w.v[k + 2] += s * Math.sin(a) * 0.5;
      }
    });
    w.rev.particles++;
  },
};
