import type { Experiment } from './types';

/** 吊り下げ実験: ひもで吊り、自重の伸びと振り子運動を比べる */
export const hang: Experiment = {
  id: 'hang', label: '吊り下げ', short: '吊り',
  hint: 'ひもで吊り、自重による伸びと振り子の揺れ、左右の衝突を観察します。',
  params: [
    { key: 'rope', label: 'ひもの長さ', min: 0.3, max: 1.0, step: 0.05, default: 0.6, rebuild: true },
    { key: 'gap', label: '左右の間隔', min: 1.3, max: 2.4, step: 0.05, default: 1.5, rebuild: true },
  ],
  actions: [{ id: 'swing', label: '左右から振る', primary: true }, { id: 'shake', label: 'ゆらす' }],
  commons: ['gravity'], clothToggle: false,
  camera: { pos: [0, 1.75, 5.7], target: [0, 1.32, 0] },
  build(w) {
    w.addTable();
    const top = 2.72, len = w.param('rope'), g = w.param('gap') / 2;
    const rod = w.addFrame({ id: 'rod', kind: 'capsule', pos: [0, top, 0], half: [1.75, 0, 0], round: 0.035, visual: 'rod', friction: 0.4 });
    for (const b of [0, 1] as const) {
      const x = w.sideX(b, g), hgt = w.bodies[b].topo.height * w.jelly[b].size;
      const y = top - len - hgt - 0.05;
      w.placeJelly(b, [x, y, 0]);
      w.addRope({ body: b, frame: rod, from: [x, top, 0], to: [x, y + hgt + 0.03, 0], segs: 8 });
    }
  },
  action(w, name) {
    if (name !== 'swing') return;
    // 外側へ持ち上げた状態に相当する初速を内向きに与える
    w.bodies.forEach((b, id) => {
      for (let i = 0; i < b.count; i++) w.v[(b.offset + i) * 3] += id ? -2.6 : 2.6;
    });
    w.rev.particles++;
  },
};
