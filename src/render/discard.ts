import * as THREE from 'three/webgpu';

let compiling = 0;
let queue: (() => void)[] = [];
/** 事前コンパイル中に捨てると、処理中の対象が GPU 側へ作り直されて残る。終わるまで破棄を遅らせる */
export function whenIdle(fn: () => void): void { if (compiling) queue.push(fn); else fn(); }
export async function guardCompile<R>(job: Promise<R>): Promise<R> {
  compiling++;
  try { return await job; } finally { if (--compiling === 0) { const q = queue; queue = []; q.forEach((f) => f()); } }
}

/**
 * 子孫のメッシュを GPU から外す。
 * 材質を共有していると、ジオメトリを捨てるだけではレンダラー内の描画オブジェクトが残り続けるため、
 * オブジェクト自身の dispose も通知する。
 */
export function discard(root: THREE.Object3D): void {
  const list: THREE.Mesh[] = [];
  root.traverse((o) => { if (o instanceof THREE.Mesh || o instanceof THREE.Line || o instanceof THREE.Points) list.push(o as THREE.Mesh); });
  whenIdle(() => list.forEach((o) => { o.geometry.dispose(); (o as any).dispatchEvent({ type: 'dispose' }); }));
}
