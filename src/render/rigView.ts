import * as THREE from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import type { Frame, World } from '../physics/world';
import type { LabMaterials } from './lab';
import { discard } from './discard';
import { T } from './tsl';

/** 治具 (台・プレート・クランプなど) を物理フレームに同期して描く */
export class RigView {
  group = new THREE.Group();
  private items: { obj: THREE.Object3D; id: number; world?: boolean }[] = [];
  private ropes: THREE.InstancedMesh[] = [];
  private clips: THREE.Object3D[] = [];
  private fingerMat: THREE.MeshPhysicalNodeMaterial;

  constructor(scene: THREE.Scene, private m: LabMaterials) {
    scene.add(this.group);
    this.fingerMat = new THREE.MeshPhysicalNodeMaterial({ transparent: true, depthWrite: false, color: 0xffffff });
    const f = T.pow(T.float(1).sub(T.abs(T.dot(T.normalView, T.positionViewDirection))), 2);
    this.fingerMat.opacityNode = f.mul(0.6).add(0.12);
  }

  rebuild(w: World): void {
    discard(this.group);
    this.group.clear(); this.items = []; this.ropes = []; this.clips = [];
    w.frames.forEach((f, id) => { const obj = this.make(f, w); if (obj) { this.group.add(obj); this.items.push({ obj, id }); } });
    for (const r of w.ropes) {
      const i = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.014, 0.014, 1, 8), this.m.teal, r.count - 1);
      i.castShadow = true; i.frustumCulled = false; this.group.add(i); this.ropes.push(i);
      // ゼリーの上面をつかむ小さな皿
      const cup = new THREE.Group(); const R = 0.3 * w.jelly[r.body].size;
      const d = this.mesh(new THREE.CylinderGeometry(R * 0.55, R, 0.05, 36), this.m.steelRound); d.position.y = -0.03; cup.add(d);
      const k = this.mesh(new THREE.SphereGeometry(0.04, 16, 12), this.m.steel); cup.add(k);
      this.group.add(cup); this.clips.push(cup);
    }
    if (w.exp.id === 'hang') this.stand();
    this.update(w);
  }

  private mesh(g: THREE.BufferGeometry, m: THREE.Material, cast = true): THREE.Mesh { const e = new THREE.Mesh(g, m); e.castShadow = cast; e.receiveShadow = true; return e; }
  private box(x: number, y: number, z: number, r: number, m: THREE.Material, cast = true): THREE.Mesh { return this.mesh(new RoundedBoxGeometry(x, y, z, 3, Math.min(r, x / 2.02, y / 2.02, z / 2.02)), m, cast); }

  private stand(): void {
    for (const x of [-1.95, 1.95]) {
      const p = this.mesh(new THREE.CylinderGeometry(0.035, 0.035, 2.86, 20), this.m.steel); p.position.set(x, 1.43, 0); this.group.add(p);
      const b = this.box(0.42, 0.06, 0.8, 0.02, this.m.rubber); b.position.set(x, 0.03, 0); this.group.add(b);
      const k = this.box(0.13, 0.13, 0.13, 0.03, this.m.teal); k.position.set(x, 2.72, 0); this.group.add(k);
    }
  }

  private make(f: Frame, w: World): THREE.Object3D | null {
    const { m } = this, g = new THREE.Group(), H = f.half;
    const put = (e: THREE.Object3D, x = 0, y = 0, z = 0) => { e.position.set(x, y, z); g.add(e); return e; };
    switch (f.visual) {
      case 'ramp': {
        put(this.box(H[0] * 2, H[1] * 2, H[2] * 2, 0.03, m.ramp));
        for (const x of [-H[0] - 0.03, H[0] + 0.03]) put(this.box(0.07, 0.2, H[2] * 2, 0.02, m.wood), x, 0.03, 0);
        put(this.box(0.03, 0.03, H[2] * 1.9, 0.01, m.teal), 0, 0.06, 0);
        return g;
      }
      case 'stopper': return this.box(H[0] * 2 + 0.1, H[1] * 2, H[2] * 2, 0.03, m.wood);
      case 'tray': {
        const e = this.box(H[0] * 2, 0.06, H[2] * 2, 0.02, m.steel); put(e, 0, H[1] - 0.03, 0);
        for (const s of [-1, 1]) { put(this.box(H[0] * 2, 0.035, 0.04, 0.015, m.steel), 0, H[1] + 0.005, s * H[2]); put(this.box(0.04, 0.035, H[2] * 2, 0.015, m.steel), s * H[0], H[1] + 0.005, 0); }
        return g;
      }
      case 'hoop': {
        const c = w.cloth!.spec, W = c.width / 2 + 0.05, D = c.depth / 2 + 0.05;
        for (const s of [-1, 1]) {
          const a = this.mesh(new THREE.CylinderGeometry(0.04, 0.04, W * 2, 20), m.steel); a.rotation.z = Math.PI / 2; put(a, 0, 0, s * D);
          const b = this.mesh(new THREE.CylinderGeometry(0.04, 0.04, D * 2, 20), m.steel); b.rotation.x = Math.PI / 2; put(b, s * W, 0, 0);
          for (const q of [-1, 1]) {
            put(this.mesh(new THREE.CylinderGeometry(0.035, 0.035, f.pos[1], 16), m.steel), s * W, -f.pos[1] / 2, q * D);
            put(this.mesh(new THREE.CylinderGeometry(0.1, 0.12, 0.05, 24), m.rubber), s * W, -f.pos[1] + 0.025, q * D);
            put(this.mesh(new THREE.SphereGeometry(0.065, 20, 14), m.teal), s * W, 0, q * D);
          }
        }
        return g;
      }
      case 'plate': {
        put(this.mesh(new THREE.CylinderGeometry(H[0], H[0], H[1] * 2, 56), m.acrylic, false));
        const r = this.mesh(new THREE.TorusGeometry(H[0], 0.018, 10, 64), m.teal); r.rotation.x = Math.PI / 2; put(r);
        put(this.mesh(new THREE.CylinderGeometry(0.03, 0.03, 2.4, 16), m.steel), 0, 1.24, 0);
        return g;
      }
      case 'glass': {
        put(this.box(H[0] * 2, H[1] * 2, H[2] * 2, 0.02, m.acrylic, false));
        for (const x of [-1, 1]) for (const z of [-1, 1]) put(this.mesh(new THREE.CylinderGeometry(0.06, 0.07, 0.07, 20), m.rubber), x * (H[0] - 0.12), -0.085, z * (H[2] - 0.12));
        return g;
      }
      case 'press': {
        put(this.box(H[0] * 2, H[1] * 2, H[2] * 2, 0.02, m.acrylic, false));
        const col = new THREE.MeshPhysicalNodeMaterial({ color: f.id.endsWith('0') ? 0xe0741f : 0x2b7fe0, roughness: 0.4, clearcoat: 0.4 });
        for (const x of [-1, 1]) for (const z of [-1, 1]) put(this.mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.13, 20), m.steel), x * (H[0] - 0.1), 0, z * (H[2] - 0.1));
        put(this.mesh(new THREE.CylinderGeometry(0.05, 0.05, 2, 20), m.steel), 0, 1.05, 0);
        put(this.mesh(new THREE.CylinderGeometry(0.16, 0.2, 0.07, 32), col), 0, 0.08, 0);
        return g;
      }
      case 'shaker': {
        put(this.box(H[0] * 2, H[1] * 2, H[2] * 2, 0.03, m.white));
        put(this.box(H[0] * 2 - 0.12, 0.012, H[2] * 2 - 0.12, 0.005, m.rubber, false), 0, H[1] - 0.003, 0);
        for (const x of [-1, 1]) put(this.box(0.3, 0.13, H[2] * 1.5, 0.04, m.steel), x * (H[0] - 0.35), -0.12, 0);
        return g;
      }
      case 'base': return this.box(H[0] * 2, H[1] * 2, H[2] * 2, 0.03, m.steel);
      case 'clamp': {
        put(this.mesh(new THREE.CylinderGeometry(H[0] + 0.04, H[0], 0.07, 44), m.steelRound), 0, 0.01, 0);
        put(this.mesh(new THREE.CylinderGeometry(0.035, 0.035, 2.4, 16), m.steel), 0, 1.2, 0);
        put(this.mesh(new THREE.TorusGeometry(H[0] + 0.03, 0.016, 10, 48), f.id.endsWith('0') ? m.wood : m.teal), 0, 0.03, 0).rotation.x = Math.PI / 2;
        return g;
      }
      case 'turntable': {
        put(this.mesh(new THREE.CylinderGeometry(H[0], H[0], H[1] * 2, 96), m.steelRound));
        for (let i = 0; i < 24; i++) { const a = (i / 24) * Math.PI * 2, e = this.box(i % 6 ? 0.12 : 0.26, 0.008, 0.022, 0.004, i % 6 ? m.rubber : m.teal, false); e.rotation.y = -a; put(e, Math.cos(a) * (H[0] - 0.2), H[1] + 0.001, Math.sin(a) * (H[0] - 0.2)); }
        put(this.mesh(new THREE.CylinderGeometry(0.5, 0.62, 0.1, 40), m.rubber), 0, -0.1, 0);
        return g;
      }
      case 'rod': { const e = this.mesh(new THREE.CylinderGeometry(f.round, f.round, 3.95, 20), m.steel); e.rotation.z = Math.PI / 2; put(e); return g; }
      case 'finger': { const e = this.mesh(new THREE.SphereGeometry(f.round * 0.92, 24, 18), this.fingerMat, false); put(e); return g; }
      default: return null;
    }
  }

  private mt = new THREE.Matrix4();
  private q = new THREE.Quaternion();
  private a = new THREE.Vector3();
  private b = new THREE.Vector3();
  private s = new THREE.Vector3();

  update(w: World): void {
    for (const { obj, id } of this.items) {
      const f = w.frames[id];
      obj.position.set(f.pos[0], f.pos[1], f.pos[2]); obj.quaternion.set(f.quat[0], f.quat[1], f.quat[2], f.quat[3]);
      if (f.visual === 'finger') obj.visible = f.collide;
    }
    w.ropes.forEach((r, i) => {
      const { x } = w;
      for (let k = 0; k < r.count - 1; k++) {
        const o = (r.start + k) * 3;
        this.a.set(x[o], x[o + 1], x[o + 2]); this.b.set(x[o + 3], x[o + 4], x[o + 5]);
        this.s.subVectors(this.b, this.a); const l = this.s.length() || 1;
        this.q.setFromUnitVectors(UP, this.s.divideScalar(l));
        this.ropes[i].setMatrixAt(k, this.mt.compose(this.a.add(this.b).multiplyScalar(0.5), this.q, this.s.set(1, l * 1.04, 1)));
        if (k === r.count - 2) { this.clips[i].position.set(x[o + 3], x[o + 4], x[o + 5]); this.clips[i].quaternion.copy(this.q).multiply(FLIP); }
      }
      this.ropes[i].instanceMatrix.needsUpdate = true;
    });
  }
}
const UP = new THREE.Vector3(0, 1, 0);
const FLIP = new THREE.Quaternion(1, 0, 0, 0);
