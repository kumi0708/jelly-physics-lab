import { MM, type JellyMetrics } from '../physics/metrics';
import { PRESETS, SHAPES } from '../physics/presets';
import type { BodyId, JellyParams, PresetId, ShapeId } from '../physics/types';
import { h, slider, type Slider } from './dom';

type NumKey = 'size' | 'mass' | 'hardness' | 'elasticity' | 'viscosity' | 'damping' | 'friction' | 'restitution' | 'opacity' | 'ior' | 'plasticity';
const pct = (v: number) => String(Math.round(v));
const ROWS: { key: NumKey; label: string; min: number; max: number; step: number; fmt: (v: number) => string; more?: boolean }[] = [
  { key: 'hardness', label: '硬さ', min: 0, max: 100, step: 1, fmt: pct },
  { key: 'elasticity', label: '弾性', min: 0, max: 100, step: 1, fmt: pct },
  { key: 'viscosity', label: '粘性', min: 0, max: 100, step: 1, fmt: pct },
  { key: 'mass', label: '質量', min: 0.3, max: 3, step: 0.01, fmt: (v) => `${Math.round(v * 300)} g` },
  { key: 'size', label: 'サイズ', min: 0.7, max: 1.3, step: 0.01, fmt: (v) => `×${v.toFixed(2)}` },
  { key: 'damping', label: '減衰率', min: 0, max: 100, step: 1, fmt: pct, more: true },
  { key: 'plasticity', label: '塑性変形率', min: 0, max: 100, step: 1, fmt: pct, more: true },
  { key: 'friction', label: '摩擦係数', min: 0, max: 1.5, step: 0.01, fmt: (v) => v.toFixed(2), more: true },
  { key: 'restitution', label: '反発係数', min: 0, max: 1, step: 0.01, fmt: (v) => v.toFixed(2), more: true },
  { key: 'opacity', label: '透明度', min: 0, max: 1, step: 0.01, fmt: (v) => `${Math.round((1 - v) * 100)}%`, more: true },
  { key: 'ior', label: '屈折率', min: 1, max: 1.8, step: 0.01, fmt: (v) => v.toFixed(2), more: true },
];
const SWATCH = ['#ff7a1a', '#e8283c', '#f3b61f', '#3fae5a', '#2b8cff', '#7a4ee0', '#f3e3c2', '#6b3a2a'];

export interface JellyPanelHost { change(id: BodyId, p: JellyParams, rebuild: boolean): void; copyTo(from: BodyId): void }

/** 片側のゼリーの設定と計測値 */
export class JellyPanel {
  el: HTMLElement;
  private sl = new Map<NumKey, Slider>();
  private preset: HTMLSelectElement;
  private shape: HTMLSelectElement;
  private color: HTMLInputElement;
  private sw: HTMLButtonElement[];
  private note: HTMLElement;
  private cells: Record<string, HTMLElement> = {};
  private p: JellyParams;

  constructor(private id: BodyId, p: JellyParams, private host: JellyPanelHost) {
    this.p = p;
    const side = id ? '右' : '左', name = id ? 'B' : 'A';
    const opt = (v: string, t: string) => h('option', { value: v }, t);
    this.preset = h('select', { 'aria-label': `${side}の材質`, onchange: () => { const k = this.preset.value as PresetId; if (PRESETS[k]) this.commit({ ...this.p, ...PRESETS[k].params, preset: k }, false); } },
      ...(Object.keys(PRESETS) as PresetId[]).map((k) => opt(k, PRESETS[k].label)), opt('custom', 'カスタム'));
    this.shape = h('select', { 'aria-label': `${side}の形`, onchange: () => this.commit({ ...this.p, shape: this.shape.value as ShapeId }, true) }, ...(Object.keys(SHAPES) as ShapeId[]).map((k) => opt(k, SHAPES[k])));
    this.color = h('input', { type: 'color', 'aria-label': `${side}の色を自由に選ぶ`, oninput: () => this.commit({ ...this.p, color: this.color.value }, false) });
    this.sw = SWATCH.map((c) => h('button', { type: 'button', class: 'sw', style: `--c:${c}`, 'data-c': c, 'aria-label': `色 ${c}`, onclick: () => this.commit({ ...this.p, color: c }, false) }));
    this.note = h('p', { class: 'note' });
    for (const r of ROWS) this.sl.set(r.key, slider({ ...r, value: p[r.key], onInput: (v) => {
      const optical = r.key === 'opacity' || r.key === 'ior' || r.key === 'size';
      this.commit({ ...this.p, [r.key]: v, preset: optical ? this.p.preset : 'custom' }, false);
    } }));
    const rows = (more: boolean) => ROWS.filter((r) => !!r.more === more).map((r) => this.sl.get(r.key)!.el);
    const cell = (k: string, label: string, wide = false) => { const v = h('b'); this.cells[k] = v; return h('div', { class: wide ? 'cell wide' : 'cell' }, h('span', {}, label), v); };
    this.el = h('section', { class: `panel jelly j${name.toLowerCase()}`, 'aria-label': `${side}のゼリー` },
      h('header', {}, h('span', { class: 'plate' }, name), h('h2', {}, `${side}のゼリー`), h('button', { type: 'button', class: 'link', onclick: () => host.copyTo(id), title: `この設定を${id ? '左' : '右'}へコピー` }, id ? '← 左へコピー' : '右へコピー →')),
      h('div', { class: 'scroll' },
        h('div', { class: 'pair' }, h('label', {}, h('span', { class: 'lab' }, '材質'), this.preset), h('label', {}, h('span', { class: 'lab' }, '形'), this.shape)),
        this.note,
        h('div', { class: 'sws' }, ...this.sw, h('label', { class: 'pick', title: '自由に選ぶ' }, this.color)),
        ...rows(false),
        h('details', {}, h('summary', {}, 'くわしい物性と見た目'), ...rows(true)),
        h('div', { class: 'metrics' },
          cell('deform', '変形率'), cell('volume', '体積維持率'), cell('stretch', '最大伸長率'), cell('speed', '速度'),
          cell('kinetic', '運動エネルギー'), cell('amplitude', '振動振幅'), cell('impacts', '衝突回数'), cell('com', '重心 x / y / z', true)),
      ));
    this.set(p);
  }

  private commit(p: JellyParams, rebuild: boolean): void { this.set(p); this.host.change(this.id, p, rebuild); }

  set(p: JellyParams): void {
    this.p = p;
    this.preset.value = p.preset; this.shape.value = p.shape; this.color.value = p.color;
    this.note.textContent = p.preset === 'custom' ? '手動で調整した物性' : `${PRESETS[p.preset].note}（近似値）`;
    this.sw.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.c === p.color)));
    for (const [k, s] of this.sl) s.set(p[k]);
    this.el.style.setProperty('--jc', p.color);
  }

  metrics(m: JellyMetrics): void {
    const c = this.cells, cm = (v: number) => ((v * MM) / 10).toFixed(1);
    c.deform.textContent = `${m.deform.toFixed(1)} %`; c.volume.textContent = `${m.volume.toFixed(1)} %`; c.stretch.textContent = `${m.stretch.toFixed(0)} %`;
    c.speed.textContent = `${cm(m.speed)} cm/s`; c.kinetic.textContent = `${(m.kinetic * 1.92).toFixed(2)} mJ`; c.amplitude.textContent = `${m.amplitude.toFixed(1)} mm`;
    c.impacts.textContent = `${m.impacts} 回`; c.com.textContent = `${m.com.map(cm).join(' / ')} cm`;
  }
}
