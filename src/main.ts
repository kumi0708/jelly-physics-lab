import * as THREE from 'three/webgpu';
import { App, type EnginePref } from './app';
import { EXPERIMENTS } from './experiments';
import type { ModeId } from './physics/types';
import './ui/style.css';

const url = new URLSearchParams(location.search);
const root = document.getElementById('app')!, canvas = document.getElementById('view') as HTMLCanvasElement, boot = document.getElementById('boot')!;

const say = (title: string, body = '') => { const t = document.createElement('h1'), p = document.createElement('p'); t.textContent = title; p.textContent = body; boot.firstElementChild!.replaceChildren(t, p); };

/** WebGPU で描けなかったとき、WebGL 2 で開き直す。Canvas は一度使った方式を変えられないため読み込みからやり直す */
function retryWithWebGL(why: string): boolean {
  if (url.has('webgl')) return false;
  console.warn('WebGPU で表示できないため WebGL 2 で開き直します:', why);
  url.set('webgl', 'auto'); location.replace(`${location.pathname}?${url}`); return true;
}

async function main(): Promise<void> {
  // WebGPU が無ければ Three.js が WebGL 2 へ切り替える
  const renderer = new THREE.WebGPURenderer({ canvas, forceWebGL: url.has('webgl'), powerPreference: 'high-performance' });
  await renderer.init();
  const lost = renderer.onDeviceLost; renderer.onDeviceLost = (i) => { lost.call(renderer, i); if (i.reason !== 'destroyed') retryWithWebGL(i.message ?? 'device lost'); };
  const app = new App(root, (url.get('engine') ?? 'auto') as EnginePref, url.get('solver') === 'nedo' ? 'nedo' : 'xpbd');
  const m = url.get('mode') as ModeId | null; if (m && EXPERIMENTS[m]) app.mode = m;
  const q = url.get('q');
  await app.start(renderer, canvas, (['low', 'medium', 'high', 'ultra'].includes(q ?? '') ? q : 'auto') as never,
    (r) => say(`実験台を準備しています ${Math.round(r * 100)}%`, '初めて開くときは、十数秒かかることがあります。'));
  if (app.blank) { if (retryWithWebGL('何も描かれていません')) return; throw new Error('描画結果が空です'); }
  boot.remove(); (window as any).__lab = app;
}

main().catch((e) => {
  console.error(e);
  if (retryWithWebGL(String(e))) return;
  say('3D表示を開始できませんでした', `ブラウザとOSを最新版にしてから、もう一度開いてください。（詳細: ${String((e as Error)?.message ?? e).slice(0, 200)}）`);
});
