import * as THREE from 'three/webgpu';
import { HALF_GAP } from '../physics/presets';

/** 画像ファイルを使わず、すべて Canvas で描くプロシージャルテクスチャ */
function canvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  return [c, c.getContext('2d')!];
}
function tex(c: HTMLCanvasElement, srgb = true): THREE.CanvasTexture {
  const t = new THREE.CanvasTexture(c);
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8; t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter;
  return t;
}
/** 内容が変わらないテクスチャは 1 枚だけ作り、品質を切り替えて描画系を作り直しても使い回す */
const cache = new Map<string, THREE.CanvasTexture>();
function shared(key: string, make: () => THREE.CanvasTexture): THREE.CanvasTexture {
  let t = cache.get(key); if (!t) { t = make(); t.userData.shared = true; cache.set(key, t); } return t;
}
function rng(seed: number): () => number { return () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }; }

/** 実験台の天板: 焼き付け塗装の目盛りと、左右の置き位置 */
export const benchTexture = () => shared('bench', drawBench);
function drawBench(): THREE.CanvasTexture {
  const W = 2560, H = 1280, S = W / 8; // 8 × 4 単位
  const [c, g] = canvas(W, H), r = rng(11);
  g.fillStyle = '#dcdcd8'; g.fillRect(0, 0, W, H);
  for (let i = 0; i < 26000; i++) { const v = 196 + r() * 36; g.fillStyle = `rgba(${v},${v - 1},${v - 5},.35)`; g.fillRect(r() * W, r() * H, 1 + r() * 2, 1 + r()); }
  const X = (x: number) => W / 2 + x * S, Y = (z: number) => H / 2 + z * S;
  // 方眼
  g.strokeStyle = 'rgba(48,90,100,.3)'; g.lineWidth = 1.6;
  for (let i = -16; i <= 16; i++) { g.beginPath(); g.moveTo(X(i * 0.2), Y(-1.5)); g.lineTo(X(i * 0.2), Y(1.5)); g.stroke(); }
  for (let i = -7; i <= 7; i++) { g.beginPath(); g.moveTo(X(-3.2), Y(i * 0.2)); g.lineTo(X(3.2), Y(i * 0.2)); g.stroke(); }
  g.strokeStyle = 'rgba(40,84,94,.5)'; g.lineWidth = 3; g.strokeRect(X(-3.2), Y(-1.5), 6.4 * S, 3 * S);
  // 手前の定規
  g.fillStyle = '#2f5660'; g.textAlign = 'center'; g.font = `600 ${S * 0.085}px ui-monospace, Menlo, monospace`;
  for (let i = -32; i <= 32; i++) {
    const L = i % 10 === 0 ? 0.13 : i % 5 === 0 ? 0.09 : 0.05;
    g.fillRect(X(i * 0.1) - 1.3, Y(1.5) - L * S, 2.6, L * S);
    if (i % 5 === 0) g.fillText(String(Math.abs(i) * 8), X(i * 0.1), Y(1.62));
  }
  // 左右の置き位置
  const R = HALF_GAP - 0.1;
  for (const [x, col, name] of [[-HALF_GAP, '#d9641a', 'A'], [HALF_GAP, '#1f74d6', 'B']] as const) {
    g.strokeStyle = col; g.lineWidth = 4; g.globalAlpha = 0.75;
    g.beginPath(); g.arc(X(x), Y(0), R * S, 0, 7); g.stroke();
    for (let k = 0; k < 72; k++) { const a = (k / 72) * Math.PI * 2, l = k % 6 ? 0.03 : 0.07; g.beginPath(); g.moveTo(X(x + Math.cos(a) * R), Y(Math.sin(a) * R)); g.lineTo(X(x + Math.cos(a) * (R + l)), Y(Math.sin(a) * (R + l))); g.stroke(); }
    g.globalAlpha = 1; g.fillStyle = col; g.font = `700 ${S * 0.17}px ui-sans-serif, "Helvetica Neue", sans-serif`; g.fillText(name, X(x), Y(1.22));
  }
  return tex(c);
}

export const woodTexture = () => shared('wood', drawWood);
function drawWood(): THREE.CanvasTexture {
  const [c, g] = canvas(1024, 256), r = rng(5);
  const gr = g.createLinearGradient(0, 0, 0, 256); gr.addColorStop(0, '#c99c67'); gr.addColorStop(0.5, '#b98a55'); gr.addColorStop(1, '#c4965f');
  g.fillStyle = gr; g.fillRect(0, 0, 1024, 256);
  for (let i = 0; i < 260; i++) {
    const y = r() * 256, a = r() * 6; g.strokeStyle = `rgba(${90 + r() * 40},${56 + r() * 26},${24 + r() * 18},${0.05 + r() * 0.16})`; g.lineWidth = 0.6 + r() * 1.8;
    g.beginPath(); for (let x = 0; x <= 1024; x += 32) g.lineTo(x, y + Math.sin(x * 0.006 + a) * 5 + Math.sin(x * 0.021 + a * 2) * 1.6); g.stroke();
  }
  const t = tex(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; return t;
}

/** ヘアライン仕上げのステンレス用の粗さマップ */
export const brushedTexture = (radial = false) => shared(`brushed${radial}`, () => drawBrushed(radial));
function drawBrushed(radial: boolean): THREE.CanvasTexture {
  const [c, g] = canvas(512, 512), r = rng(3);
  g.fillStyle = '#8a8a8a'; g.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 1500; i++) {
    const v = 100 + r() * 110; g.strokeStyle = `rgba(${v},${v},${v},.25)`; g.lineWidth = 0.6 + r();
    g.beginPath();
    if (radial) { const a = r() * 7; g.arc(256, 256, r() * 256, a, a + 1 + r() * 2.5); } else { const y = r() * 512, x = r() * 512; g.moveTo(x, y); g.lineTo(x + 120 + r() * 300, y); }
    g.stroke();
  }
  const t = tex(c, false); t.wrapS = t.wrapT = THREE.RepeatWrapping; return t;
}

/** 窓の外。被写界深度の奥にあるので、最初からぼけた色面として描く */
export const outsideTexture = () => shared('outside', drawOutside);
function drawOutside(): THREE.CanvasTexture {
  const [c, g] = canvas(512, 512), r = rng(23);
  const s = g.createLinearGradient(0, 0, 0, 512); s.addColorStop(0, '#dfeefc'); s.addColorStop(0.55, '#f6fbff'); s.addColorStop(1, '#eaf3df');
  g.fillStyle = s; g.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 130; i++) {
    const y = 230 + r() * 290, k = r(); g.fillStyle = `hsla(${96 + k * 40},${12 + k * 14}%,${66 + r() * 24}%,.5)`;
    g.beginPath(); g.ellipse(r() * 512, y, 18 + r() * 52, 14 + r() * 38, r() * 3, 0, 7); g.fill();
  }
  // Safari は Canvas の filter に対応しないので、縮小と拡大を繰り返してぼかす
  for (const n of [128, 32, 24]) { const [m, q] = canvas(n, n); q.imageSmoothingQuality = 'high'; q.drawImage(c, 0, 0, n, n); g.imageSmoothingQuality = 'high'; g.drawImage(m, 0, 0, 512, 512); }
  return tex(c);
}

/** 背景の計測器の画面。左右の揺れの波形を実データで描く */
export class ScopeScreen {
  texture: THREE.CanvasTexture;
  private g: CanvasRenderingContext2D;
  constructor() { const [c, g] = canvas(384, 256); this.g = g; this.texture = tex(c); this.draw([], ['#ff8a3a', '#53a4ff']); }
  draw(h: { t: number; wobble: [number, number] }[], col: [string, string]): void {
    const g = this.g; g.fillStyle = '#0c1c20'; g.fillRect(0, 0, 384, 256);
    g.strokeStyle = 'rgba(120,190,196,.22)'; g.lineWidth = 1;
    for (let i = 1; i < 8; i++) { g.beginPath(); g.moveTo(i * 48, 0); g.lineTo(i * 48, 256); g.stroke(); }
    for (let i = 1; i < 6; i++) { g.beginPath(); g.moveTo(0, i * 42.7); g.lineTo(384, i * 42.7); g.stroke(); }
    if (h.length > 1) {
      const t1 = h[h.length - 1].t; let mx = 4;
      for (const s of h) if (s.t > t1 - 4) mx = Math.max(mx, Math.abs(s.wobble[0]), Math.abs(s.wobble[1]));
      for (const k of [0, 1] as const) {
        g.strokeStyle = col[k]; g.lineWidth = 4; g.beginPath();
        for (const s of h) if (s.t > t1 - 4) g.lineTo(384 * (1 - (t1 - s.t) / 4), (k ? 182 : 74) - (s.wobble[k] / mx) * 52);
        g.stroke();
      }
    }
    this.texture.needsUpdate = true;
  }
}
