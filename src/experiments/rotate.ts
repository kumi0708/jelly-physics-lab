import { quatAxis } from '../physics/math';
import type { Experiment } from './types';

/** 回転実験: 回転台の遠心力と摩擦のせめぎ合いを見る */
export const rotate: Experiment = {
  id: 'rotate', label: '回転', short: '回転',
  hint: '回転台の速さが少しずつ上がります。外へ傾き、摩擦が負けた側から滑り出します。',
  params: [
    { key: 'rpm', label: '回転数', min: 0, max: 90, step: 1, default: 24, unit: ' rpm' },
    { key: 'radius', label: '中心からの距離', min: 0.75, max: 1.3, step: 0.05, default: 0.95, rebuild: true },
  ],
  actions: [{ id: 'restart', label: '最初から回す', primary: true }, { id: 'brake', label: '急停止' }],
  commons: ['gravity'], clothToggle: true,
  camera: { pos: [0, 3.2, 4.9], target: [0, 0.35, 0] },
  build(w) {
    w.addTable();
    w.addFrame({ id: 'turn', kind: 'cyl', pos: [0, 0.14, 0], half: [2.05, 0.06, 0], round: 0.02, friction: 1.8, visual: 'turntable' });
    const r = w.param('radius');
    w.placeJelly(0, [-r, 0.2, 0]); w.placeJelly(1, [r, 0.2, 0]);
    w.setCloth({ kind: 'sheet', width: 3.5, depth: 2.6, spacing: w.cfg.mesh.clothSpacing, holeSize: 0, center: [0, 1.4, 0], framed: false }, false);
    w.state.ang = 0; w.state.om = 0; w.state.brake = 0;
  },
  update(w, h) {
    const goal = w.state.brake || w.t < 0.4 ? 0 : (w.param('rpm') * 2 * Math.PI) / 60;
    const rate = (w.state.brake ? 30 : 0.9) * h;
    w.state.om += Math.max(-rate, Math.min(rate, goal - w.state.om));
    w.state.ang = (w.state.ang + w.state.om * h) % (Math.PI * 2);
    w.frame('turn').quat = quatAxis(0, 1, 0, w.state.ang);
  },
  action(w, name) { if (name === 'brake') w.state.brake = w.state.brake ? 0 : 1; },
};
