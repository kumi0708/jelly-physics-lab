import * as THREE from 'three/webgpu';
import { App, type EnginePref } from './app';
import { EXPERIMENTS } from './experiments';
import type { ModeId } from './physics/types';
import './ui/style.css';

const url = new URLSearchParams(location.search);
const root = document.getElementById('app')!, canvas = document.getElementById('view') as HTMLCanvasElement, boot = document.getElementById('boot')!;

async function main(): Promise<void> {
  const make = async (forceWebGL: boolean) => { const r = new THREE.WebGPURenderer({ canvas, forceWebGL, powerPreference: 'high-performance' }); await r.init(); return r; };
  // WebGPU が無ければ Three.js が WebGL 2 へ切り替える。初期化に失敗したときも WebGL 2 で再試行する
  const renderer = await make(url.has('webgl')).catch(() => make(true));
  const app = new App(root, (url.get('engine') ?? 'auto') as EnginePref);
  const m = url.get('mode') as ModeId | null; if (m && EXPERIMENTS[m]) app.mode = m;
  const q = url.get('q'); await app.start(renderer, canvas, (['low', 'medium', 'high', 'ultra'].includes(q ?? '') ? q : 'auto') as never);
  boot.remove(); (window as any).__lab = app;
}

main().catch((e) => {
  console.error(e);
  boot.innerHTML = '<div><h1>3D表示を開始できませんでした</h1><p>WebGPU または WebGL 2 が必要です。ブラウザを最新版にするか、設定でハードウェアアクセラレーションを有効にしてから、もう一度開いてください。</p></div>';
});
