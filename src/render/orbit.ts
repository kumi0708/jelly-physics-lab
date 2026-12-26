import * as THREE from 'three/webgpu';

/** 慣性付きの軌道カメラ。入力の割り当ては input.ts が担当し、ここは姿勢だけを扱う */
export class Orbit {
  target = new THREE.Vector3();
  auto = false;
  private az = 0; private el = 0.3; private r = 5;
  private to = { az: 0, el: 0.3, r: 5, t: new THREE.Vector3() };
  private home = { az: 0, el: 0.3, r: 5, t: new THREE.Vector3() };
  private clock = 0;

  setHome(pos: [number, number, number], target: [number, number, number], jump: boolean): void {
    const t = new THREE.Vector3(...target), d = new THREE.Vector3(...pos).sub(t), r = d.length();
    this.home = { az: Math.atan2(d.x, d.z), el: Math.asin(d.y / r), r, t };
    this.reset(); if (jump) this.snap();
  }
  reset(): void { this.to = { ...this.home, t: this.home.t.clone() }; this.az = ((this.az + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI; }
  private snap(): void { this.az = this.to.az; this.el = this.to.el; this.r = this.to.r; this.target.copy(this.to.t); }
  rotate(dx: number, dy: number): void { this.to.az -= dx * 0.0055; this.to.el = Math.min(1.45, Math.max(0.03, this.to.el + dy * 0.0055)); }
  zoom(f: number): void { this.to.r = Math.min(10, Math.max(1.9, this.to.r * f)); }
  pan(dx: number, dy: number, cam: THREE.PerspectiveCamera, height: number): void {
    const s = (2 * this.r * Math.tan((cam.fov * Math.PI) / 360)) / height;
    const x = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 0), y = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 1);
    this.to.t.addScaledVector(x, -dx * s).addScaledVector(y, dy * s);
    this.to.t.set(clamp(this.to.t.x, -2.5, 2.5), clamp(this.to.t.y, 0.05, 2.8), clamp(this.to.t.z, -1.8, 1.8));
  }
  update(cam: THREE.PerspectiveCamera, dt: number): void {
    const k = 1 - Math.exp(-dt * 11);
    let az = this.to.az, el = this.to.el;
    if (this.auto) { this.clock += dt; az += Math.sin(this.clock * 0.32) * 0.75; el = clamp(el + Math.sin(this.clock * 0.21) * 0.1, 0.05, 1.4); }
    this.az += (az - this.az) * k; this.el += (el - this.el) * k; this.r += (this.to.r - this.r) * k; this.target.lerp(this.to.t, k);
    const c = Math.cos(this.el);
    cam.position.set(this.target.x + Math.sin(this.az) * c * this.r, Math.max(0.09, this.target.y + Math.sin(this.el) * this.r), this.target.z + Math.cos(this.az) * c * this.r);
    cam.lookAt(this.target); cam.updateMatrixWorld();
  }
}
const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));
