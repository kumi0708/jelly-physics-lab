import { HIT } from './contacts';
import { tetVolume } from './jellyMesh';
import type { World } from './world';

/** 左右のゼリーの計測値。描画側のミラーに対して毎フレーム計算する */
export interface JellyMetrics {
  /** 辺の RMS ひずみ (%) */
  deform: number;
  /** 体積維持率 (%) */
  volume: number;
  /** 最大伸長率 (%) */
  stretch: number;
  com: [number, number, number];
  speed: number;
  kinetic: number;
  /** 直近 0.6 秒の揺れ幅 (mm 相当) */
  amplitude: number;
  impacts: number;
}

export interface Sample { t: number; deform: [number, number]; wobble: [number, number] }

/** 1 シーン単位を何 mm とみなすか (表示用) */
export const MM = 80;

export class Metrics {
  now: [JellyMetrics, JellyMetrics] = [blank(), blank()];
  history: Sample[] = [];
  private last = -1;
  private quiet = [0, 0];
  private mean = [0, 0];

  reset(): void { this.now = [blank(), blank()]; this.history = []; this.last = -1; this.quiet = [0, 0]; this.mean = [0, 0]; }

  update(w: World, hits: Float32Array): void {
    const dt = this.last < 0 ? 0 : w.t - this.last;
    if (this.last >= 0 && dt <= 0) return;
    this.last = w.t;
    const sample: Sample = { t: w.t, deform: [0, 0], wobble: [0, 0] };
    w.bodies.forEach((b, id) => {
      const m = this.now[id], { topo, offset, count, size } = b, { x, v } = w;
      let sq = 0, mx = 0;
      const ne = topo.edgeLen.length;
      for (let e = 0; e < ne; e++) {
        const i = (topo.edges[e * 2] + offset) * 3, j = (topo.edges[e * 2 + 1] + offset) * 3;
        const s = Math.hypot(x[i] - x[j], x[i + 1] - x[j + 1], x[i + 2] - x[j + 2]) / (topo.edgeLen[e] * size) - 1;
        sq += s * s; if (s > mx) mx = s;
      }
      m.deform = Math.sqrt(sq / ne) * 100; m.stretch = mx * 100;
      let vol = 0;
      for (let t = 0; t < topo.tetVol.length; t++) vol += tetVolume(x, topo.tets, t, offset);
      m.volume = (vol / (topo.volume * size ** 3)) * 100;
      let cx = 0, cy = 0, cz = 0, ux = 0, uy = 0, uz = 0, ke = 0, tx = 0, ty = 0, bx = 0, by = 0, nt = 0, nb = 0;
      for (let i = 0; i < count; i++) {
        const k = (offset + i) * 3, f = topo.massFrac[i];
        cx += x[k] * f; cy += x[k + 1] * f; cz += x[k + 2] * f; ux += v[k] * f; uy += v[k + 1] * f; uz += v[k + 2] * f;
        ke += 0.5 * f * (v[k] ** 2 + v[k + 1] ** 2 + v[k + 2] ** 2);
      }
      for (const i of topo.topCap) { const k = (offset + i) * 3; tx += x[k]; ty += x[k + 1]; nt++; }
      for (const i of topo.bottomCap) { const k = (offset + i) * 3; bx += x[k]; by += x[k + 1]; nb++; }
      m.com = [cx, cy, cz]; m.speed = Math.hypot(ux, uy, uz); m.kinetic = ke * w.jelly[id].mass;
      // 上面と底面の相対変位から、ゆっくりした成分を除いたものを揺れとみなす
      const sx = tx / nt - bx / nb, sy = ty / nt - by / nb;
      const signal = (Math.abs(sx) > 1e-6 ? sx : 0) + (sy - topo.height * size);
      if (dt === 0) this.mean[id] = signal;
      this.mean[id] += (signal - this.mean[id]) * (1 - Math.exp(-dt * 2.5));
      const wob = (signal - this.mean[id]) * MM;
      sample.deform[id] = m.deform; sample.wobble[id] = wob;
      let lo = wob, hi = wob;
      for (let i = this.history.length - 1; i >= 0 && this.history[i].t > w.t - 0.6; i--) { const q = this.history[i].wobble[id]; if (q < lo) lo = q; if (q > hi) hi = q; }
      m.amplitude = hi - lo;
      // 0.08 秒以上離れたあとの再接触を 1 回の衝突と数える
      const touch = hits[HIT.AB] + hits[id ? HIT.B_SOLID : HIT.A_SOLID] > 0;
      if (touch) { if (this.quiet[id] > 0.08) m.impacts++; this.quiet[id] = 0; } else this.quiet[id] += dt;
    });
    this.history.push(sample);
    while (this.history.length && this.history[0].t < w.t - 12) this.history.shift();
  }
}

function blank(): JellyMetrics {
  return { deform: 0, volume: 100, stretch: 0, com: [0, 0, 0], speed: 0, kinetic: 0, amplitude: 0, impacts: 0 };
}
