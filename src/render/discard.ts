import * as THREE from 'three/webgpu';

/**
 * 子孫のメッシュを GPU から外す。
 * 材質を共有していると、ジオメトリを捨てるだけではレンダラー内の描画オブジェクトが残り続けるため、
 * オブジェクト自身の dispose も通知する。
 */
export function discard(root: THREE.Object3D): void {
  root.traverse((o) => {
    if (o instanceof THREE.Mesh || o instanceof THREE.Line || o instanceof THREE.Points) {
      (o as THREE.Mesh).geometry.dispose();
      (o as any).dispatchEvent({ type: 'dispose' });
    }
  });
}
