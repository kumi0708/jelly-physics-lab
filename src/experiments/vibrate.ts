import { smooth } from '../physics/math';
import type { Experiment } from './types';

/** 振動実験: 同じ台で揺らし、共振と減衰の違いを見る */
export const vibrate: Experiment = {
  id: 'vibrate', label: '振動', short: '振動',
  hint: '同じ振動台に載せます。周波数を変えると、左右で別々に大きく揺れる点が見つかります。',
  params: [], actions: [{ id: 'start', label: '加振する', primary: true }, { id: 'stop', label: '止める' }],
  commons: ['vibFreq', 'vibAmp', 'vibDir', 'vibDuration', 'gravity'], clothToggle: true,
  camera: { pos: [0, 1.75, 5.2], target: [0, 0.55, 0] },
  build(w) {
    w.addTable();
    w.addFrame({ id: 'shaker', kind: 'box', pos: [0, 0.2, 0], half: [2.0, 0.06, 1.0], round: 0.03, friction: 5, visual: 'shaker' });
    w.placeJelly(0, [-0.95, 0.27, 0]); w.placeJelly(1, [0.95, 0.27, 0]);
    w.setCloth({ kind: 'sheet', width: 3.4, depth: 2.4, spacing: w.cfg.mesh.clothSpacing, holeSize: 0, center: [0, 1.5, 0], framed: false }, false);
    w.state.start = 0.6; w.state.phase = 0; w.state.on = 0;
  },
  update(w, h) {
    const c = w.common, dt = w.t - w.state.start;
    // 周波数を途中で変えても位置が跳ばないよう位相を積算する
    const env = smooth(dt / 0.4) * (1 - smooth((dt - c.vibDuration) / 0.4));
    w.state.on = env;
    w.state.phase += 2 * Math.PI * c.vibFreq * h;
    const s = Math.sin(w.state.phase) * c.vibAmp * env, q = Math.cos(w.state.phase) * c.vibAmp * env;
    const f = w.frame('shaker');
    f.pos = [c.vibDir === 1 || c.vibDir === 3 ? s : 0, 0.2 + (c.vibDir === 0 ? s : 0), c.vibDir === 2 ? s : c.vibDir === 3 ? q : 0];
  },
  action(w, name) {
    if (name === 'start') { w.state.start = w.t; w.state.phase = 0; }
    if (name === 'stop') w.state.start = w.t - w.common.vibDuration;
  },
};
