import type { Sample } from '../physics/metrics';

/** 左右の時間変化を重ねて描く記録計。1 目盛り 1 秒、直近 8 秒 */
export class Graph {
  readonly el: HTMLCanvasElement;
  constructor(private key: 'deform' | 'wobble', private unit: string) {
    this.el = document.createElement('canvas'); this.el.className = 'graph';
    this.el.setAttribute('role', 'img'); this.el.setAttribute('aria-label', key === 'deform' ? '変形率の時間変化' : '揺れの時間変化');
  }
  draw(hist: Sample[], colors: [string, string]): void {
    const c = this.el, dpr = Math.min(2, devicePixelRatio || 1), W = c.clientWidth, H = c.clientHeight;
    if (!W || !H) return;
    if (c.width !== Math.round(W * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
    const g = c.getContext('2d')!; g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const span = 8, t1 = hist.length ? hist[hist.length - 1].t : 0, sym = this.key === 'wobble', pad = 26;
    let mx = sym ? 4 : 6;
    for (const s of hist) if (s.t > t1 - span) mx = Math.max(mx, Math.abs(s[this.key][0]), Math.abs(s[this.key][1]));
    const step = nice(mx / 2), top = Math.ceil(mx / step) * step;
    const X = (t: number) => W - (t1 - t) * ((W - pad) / span), Y = (v: number) => (sym ? H / 2 - (v / top) * (H / 2 - 7) : H - 7 - (v / top) * (H - 15));
    g.font = '9.5px ui-monospace, Menlo, monospace'; g.lineWidth = 1; g.textAlign = 'right'; g.textBaseline = 'middle';
    for (let v = sym ? -top : 0; v <= top + 1e-6; v += step) { g.strokeStyle = v === 0 ? 'rgba(22,51,58,.38)' : 'rgba(22,51,58,.1)'; g.beginPath(); g.moveTo(pad, Y(v)); g.lineTo(W, Y(v)); g.stroke(); g.fillStyle = 'rgba(22,51,58,.66)'; g.fillText(String(+v.toFixed(1)), pad - 4, Y(v)); }
    g.strokeStyle = 'rgba(22,51,58,.1)';
    for (let s = Math.ceil(t1 - span); s <= t1; s++) { const x = X(s); if (x > pad) { g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke(); } }
    g.save(); g.beginPath(); g.rect(pad, 0, W - pad, H); g.clip();
    for (const k of [0, 1] as const) {
      g.strokeStyle = colors[k]; g.lineWidth = 1.9; g.lineJoin = 'round'; if (k) g.setLineDash([6, 2.5]);
      g.beginPath(); for (const s of hist) if (s.t > t1 - span - 0.2) g.lineTo(X(s.t), Y(s[this.key][k])); g.stroke(); g.setLineDash([]);
    }
    g.restore();
    g.textAlign = 'left'; g.fillStyle = 'rgba(22,51,58,.66)'; g.fillText(this.unit, pad + 4, 8);
  }
}
function nice(v: number): number { const p = Math.pow(10, Math.floor(Math.log10(v))), f = v / p; return (f > 5 ? 10 : f > 2 ? 5 : f > 1 ? 2 : 1) * p; }
