import * as THREE from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import type { Optics } from './optics';
import { benchTexture, brushedTexture, outsideTexture, ScopeScreen, woodTexture } from './textures';
import { T, type N } from './tsl';

/** 研究室の材質一式。治具の描画でも使う */
export class LabMaterials {
  bench: THREE.MeshPhysicalNodeMaterial;
  wood: THREE.MeshPhysicalNodeMaterial;
  steel: THREE.MeshPhysicalNodeMaterial;
  steelRound: THREE.MeshPhysicalNodeMaterial;
  white: THREE.MeshPhysicalNodeMaterial;
  rubber: THREE.MeshPhysicalNodeMaterial;
  glass: THREE.MeshPhysicalNodeMaterial;
  acrylic: THREE.MeshPhysicalNodeMaterial;
  teal: THREE.MeshPhysicalNodeMaterial;
  ramp: THREE.MeshPhysicalNodeMaterial;
  /** 天板に落ちる色付きの影の強さ。斜面が光を遮る実験では 0 にする */
  benchTint = T.uniform(1);

  constructor(private optics: Optics) {
    const M = (p: THREE.MeshPhysicalMaterialParameters) => new THREE.MeshPhysicalNodeMaterial(p as any);
    this.bench = M({ map: benchTexture(), roughness: 0.42, clearcoat: 0.16, clearcoatRoughness: 0.22 });
    const wood = woodTexture();
    this.wood = M({ map: wood, roughness: 0.5, clearcoat: 0.15, clearcoatRoughness: 0.4 });
    this.steel = M({ color: 0xc9ced1, metalness: 1, roughness: 0.42, roughnessMap: brushedTexture() });
    this.steelRound = M({ color: 0xc9ced1, metalness: 1, roughness: 0.42, roughnessMap: brushedTexture(true) });
    this.white = M({ color: 0xf1f1ee, roughness: 0.38, clearcoat: 0.3, clearcoatRoughness: 0.25 });
    this.rubber = M({ color: 0x3c4a4e, roughness: 0.82 });
    this.teal = M({ color: 0x2f7f86, roughness: 0.45, clearcoat: 0.3 });
    this.ramp = M({ color: 0xc3cbc9, roughness: 0.62 });
    for (const m of [this.bench, this.ramp, this.wood, this.steel, this.steelRound, this.white, this.rubber]) this.receive(m);
    this.glass = this.glassy(0xffffff, 0.05, 0.75);
    this.acrylic = this.glassy(0xdff3f6, 0.1, 0.62); this.acrylic.envMapIntensity = 0.8;
  }

  /** ゼリーを透過した色付きの光を受ける */
  receive(m: THREE.MeshPhysicalNodeMaterial): void {
    const up = T.smoothstep(0.35, 0.8, T.normalWorld.y);
    const s = this.optics.sunlight(T.positionWorld);
    // materialColor は map を含む
    m.colorNode = T.materialColor.mul(T.mix(T.vec3(1), s, m === this.bench ? up.mul(this.benchTint) : up));
  }

  glassy(color: number, base: number, edge: number): THREE.MeshPhysicalNodeMaterial {
    const m = new THREE.MeshPhysicalNodeMaterial({ color, roughness: 0.03, metalness: 0, transparent: true, depthWrite: false, side: THREE.DoubleSide, envMapIntensity: 1.6, clearcoat: 1, clearcoatRoughness: 0.02 });
    const f = T.pow(T.float(1).sub(T.abs(T.dot(T.normalView, T.positionViewDirection))), 2.6);
    m.opacityNode = T.mix(T.float(base), T.float(edge), f);
    return m;
  }
}

const box = (w: number, h: number, d: number, r = 0.02) => new RoundedBoxGeometry(w, h, d, 3, Math.min(r, w / 2.01, h / 2.01, d / 2.01));

export class Lab {
  group = new THREE.Group();
  scope = new ScopeScreen();
  private sky: THREE.CanvasTexture = outsideTexture();

  constructor(scene: THREE.Scene, readonly m: LabMaterials) {
    scene.add(this.group);
    this.bench(); this.room(); this.shelf(); this.glassware(); this.instruments();
  }

  private add(g: THREE.BufferGeometry, mat: THREE.Material, x: number, y: number, z: number, o: { cast?: boolean; recv?: boolean; ry?: number; parent?: THREE.Object3D } = {}): THREE.Mesh {
    const e = new THREE.Mesh(g, mat); e.position.set(x, y, z); e.rotation.y = o.ry ?? 0;
    e.castShadow = o.cast ?? true; e.receiveShadow = o.recv ?? true; (o.parent ?? this.group).add(e); return e;
  }

  private bench(): void {
    const top = new THREE.PlaneGeometry(8, 4); top.rotateX(-Math.PI / 2);
    this.add(top, this.m.bench, 0, 0, 0, { cast: false });
    const plain = this.m.white;
    this.add(box(13, 0.12, 6.4, 0.03), plain, 0, -0.064, -0.95, { cast: false });
    this.add(box(13, 0.2, 0.09, 0.02), this.m.wood, 0, -0.1, 2.29, { cast: false });
    this.add(box(13, 0.035, 0.1, 0.01), this.m.steel, 0, -0.225, 2.29, { cast: false });
    this.add(box(12.6, 1.6, 5.6, 0.02), new THREE.MeshStandardNodeMaterial({ color: 0xdedfda, roughness: 0.7 }), 0, -1.05, -0.9, { cast: false });
  }

  private room(): void {
    const wall = new THREE.MeshStandardNodeMaterial({ roughness: 0.95 });
    const wp = T.positionWorld as N;
    wall.emissiveNode = T.mix(T.vec3(0.3, 0.29, 0.27), T.vec3(0.42, 0.42, 0.4), T.smoothstep(-2, 5, wp.y)).mul(T.mix(T.float(1.15), T.float(0.8), T.smoothstep(-4, 7, wp.x)));
    wall.colorNode = T.mix(T.color(0xd8d8cf), T.color(0xeeeee7), T.smoothstep(-1, 4.5, wp.y)).mul(T.mix(T.float(1.05), T.float(0.86), T.smoothstep(-3, 6, wp.x)));
    this.add(new THREE.PlaneGeometry(26, 12), wall, 0, 3, -7.4, { cast: false });
    const floor = new THREE.PlaneGeometry(30, 20); floor.rotateX(-Math.PI / 2);
    this.add(floor, new THREE.MeshStandardNodeMaterial({ color: 0xc5bba8, roughness: 0.8 }), 0, -2.6, 0, { cast: false });
    // 左奥の大きな窓
    const glow = new THREE.MeshBasicNodeMaterial();
    glow.colorNode = T.texture(this.sky).rgb.mul(1.45);
    const wx = -3.7, wy = 3.1, wz = -7.3, W = 6.4, H = 4.4;
    this.add(new THREE.PlaneGeometry(W, H), glow, wx, wy, wz, { cast: false, recv: false });
    const fr = this.m.white, bar = 0.13;
    for (const dx of [-W / 2, -W / 6, W / 6, W / 2]) this.add(box(bar, H + bar, 0.18), fr, wx + dx, wy, wz + 0.08, { cast: false });
    for (const dy of [-H / 2, H * 0.17, H / 2]) this.add(box(W + bar, bar, 0.18), fr, wx, wy + dy, wz + 0.08, { cast: false });
    this.add(box(W + 0.7, 0.12, 0.6), this.m.wood, wx, wy - H / 2 - 0.1, wz + 0.25, { cast: false });
  }

  private shelf(): void {
    const { wood, steel, white } = this.m;
    for (const y of [1.5, 2.7]) this.add(box(5.6, 0.09, 0.75), wood, 3.9, y, -6.75, { cast: false });
    for (const x of [1.35, 6.4]) this.add(box(0.05, 3.3, 0.05), steel, x, 1.6, -6.45, { cast: false });
    const tint = [0xdfeef0, 0xf3e2c4, 0xc7dfd2, 0xf0f0ea, 0xe7cdb8];
    let x = 1.8, i = 0;
    for (const y of [1.55, 2.75]) {
      for (x = 1.8; x < 6.2; x += 0.52 + (i % 3) * 0.1, i++) {
        const h = 0.42 + ((i * 37) % 5) * 0.1, r = 0.13 + ((i * 13) % 4) * 0.02;
        if (i % 4 === 3) this.add(box(0.34, h * 0.8, 0.3), white, x, y + h * 0.4, -6.7, { cast: false });
        else {
          this.add(new THREE.CylinderGeometry(r, r, h, 20), new THREE.MeshPhysicalNodeMaterial({ color: tint[i % 5], roughness: 0.15, clearcoat: 1 }), x, y + h / 2, -6.7, { cast: false });
          this.add(new THREE.CylinderGeometry(r * 0.75, r * 0.75, 0.09, 20), i % 2 ? wood : steel, x, y + h + 0.045, -6.7, { cast: false });
        }
      }
    }
  }

  /** 回転体のガラス器具と、その中の液体 */
  private glassware(): void {
    const { glass, wood } = this.m;
    const lathe = (p: [number, number][]) => new THREE.LatheGeometry(p.map((q) => new THREE.Vector2(q[0], q[1])), 40);
    const liquid = (c: number) => new THREE.MeshPhysicalNodeMaterial({ color: c, roughness: 0.05, transparent: true, opacity: 0.62, clearcoat: 1 });
    const ticks = (r: number, h: number, x: number, z: number) => {
      for (let i = 1; i < 6; i++) this.add(new THREE.CylinderGeometry(r + 0.003, r + 0.003, 0.006, 24, 1, true, -0.35, i % 2 ? 0.35 : 0.7), this.m.white, x, (h * i) / 6.5, z, { cast: false });
    };
    // ビーカー
    const beaker = (x: number, z: number, r: number, h: number, c: number, fill: number) => {
      this.add(lathe([[0, 0.015], [r * 0.94, 0.015], [r, 0.05], [r, h], [r * 1.07, h + 0.03], [r * 1.05, h + 0.035], [r * 0.97, h], [r * 0.97, 0.06], [0, 0.04]]), glass, x, 0, z);
      this.add(new THREE.CylinderGeometry(r * 0.955, r * 0.94, h * fill, 32), liquid(c), x, 0.05 + (h * fill) / 2, z, { cast: false });
      ticks(r, h, x, z);
    };
    beaker(-3.0, -1.95, 0.36, 0.86, 0x9fd6cf, 0.45);
    beaker(3.25, -2.35, 0.42, 1.0, 0xf1cf93, 0.35);
    beaker(-3.75, -1.35, 0.24, 0.56, 0xffffff, 0.6);
    // 三角フラスコ
    const flask: [number, number][] = [[0, 0.015], [0.43, 0.015], [0.46, 0.06], [0.44, 0.13], [0.15, 0.78], [0.13, 0.86], [0.13, 1.1], [0.165, 1.14], [0.15, 1.15], [0.11, 1.1], [0.11, 0.86], [0.13, 0.76], [0.42, 0.13], [0.43, 0.06], [0, 0.04]];
    this.add(lathe(flask), glass, -2.15, 0, -2.45);
    this.add(lathe([[0, 0.05], [0.42, 0.06], [0.42, 0.13], [0.29, 0.4], [0, 0.4]]), liquid(0xe98f6b), -2.15, 0, -2.45, { cast: false });
    // メスシリンダー
    this.add(lathe([[0, 0], [0.24, 0], [0.24, 0.03], [0.13, 0.07], [0.12, 0.1], [0.12, 1.55], [0.15, 1.6], [0.11, 1.55], [0.11, 0.12], [0, 0.11]]), glass, 2.45, 0, -2.6);
    this.add(new THREE.CylinderGeometry(0.108, 0.108, 0.8, 24), liquid(0x7db7e8), 2.45, 0.52, -2.6, { cast: false });
    // 木製の試験管立て
    const rack = new THREE.Group(); rack.position.set(-0.55, 0, -2.75); rack.rotation.y = 0.06; this.group.add(rack);
    const P = { parent: rack };
    this.add(box(1.7, 0.07, 0.36), wood, 0, 0.04, 0, P); this.add(box(1.7, 0.05, 0.36), wood, 0, 0.56, 0, P);
    for (const x of [-0.82, 0.82]) this.add(box(0.06, 0.6, 0.34), wood, x, 0.3, 0, P);
    const cols = [0xf2a65a, 0xffffff, 0x8ecae6, 0xb7d7a8, 0xffffff, 0xf4d58d];
    cols.forEach((c, i) => {
      const x = -0.66 + i * 0.265;
      this.add(lathe([[0, 0.09], [0.05, 0.105], [0.075, 0.16], [0.075, 0.95], [0.09, 0.97], [0.068, 0.95], [0.068, 0.16], [0, 0.1]]), glass, x, 0, 0, { ...P, cast: false });
      if (c !== 0xffffff) this.add(new THREE.CylinderGeometry(0.066, 0.05, 0.36, 16), liquid(c), x, 0.32, 0, { ...P, cast: false });
    });
  }

  private instruments(): void {
    const { white, steel, rubber, teal, wood } = this.m;
    // 波形モニター
    const g = new THREE.Group(); g.position.set(1.05, 0, -2.75); g.rotation.y = -0.1; this.group.add(g);
    const P = { parent: g };
    this.add(box(1.5, 0.92, 0.5, 0.07), white, 0, 0.52, 0, P);
    this.add(box(1.02, 0.7, 0.02, 0.03), rubber, -0.18, 0.53, 0.25, P);
    const scr = new THREE.MeshBasicNodeMaterial(); scr.colorNode = T.texture(this.scope.texture).rgb.mul(1.25);
    this.add(new THREE.PlaneGeometry(0.93, 0.61), scr, -0.18, 0.53, 0.264, { ...P, cast: false, recv: false });
    for (let i = 0; i < 3; i++) { const k = this.add(new THREE.CylinderGeometry(0.06, 0.066, 0.06, 24), i === 1 ? teal : steel, 0.53, 0.75 - i * 0.2, 0.28, P); k.rotation.x = Math.PI / 2; }
    for (const x of [-0.6, 0.6]) this.add(box(0.14, 0.06, 0.4), rubber, x, 0.03, 0, P);
    // 電子天びん
    const s = new THREE.Group(); s.position.set(3.75, 0, -1.3); s.rotation.y = -0.35; this.group.add(s);
    const Q = { parent: s };
    this.add(box(0.95, 0.16, 1.05, 0.05), white, 0, 0.1, 0, Q);
    this.add(new THREE.CylinderGeometry(0.36, 0.36, 0.03, 40), this.m.steelRound, 0, 0.215, -0.12, Q);
    this.add(box(0.42, 0.012, 0.15), rubber, -0.12, 0.184, 0.4, Q);
    // スタンドと温度計
    this.add(box(0.7, 0.05, 0.5), steel, -4.3, 0.03, -2.4); this.add(new THREE.CylinderGeometry(0.022, 0.022, 2.6, 16), steel, -4.3, 1.3, -2.55);
    this.add(new THREE.CylinderGeometry(0.018, 0.018, 0.8, 12), steel, -3.95, 1.9, -2.55).rotation.z = Math.PI / 2;
    this.add(box(0.5, 0.06, 0.36), wood, 4.5, 0.03, -2.6);
  }
}

/** 反射用の環境。左奥の窓と天井の拡散光、手前の暗部で、つやの形を作る */
let envCache: THREE.Texture | null = null;
/** 環境反射用の自作シーンを 1 度だけ焼く。結果はレンダラーと同じ寿命で使い回す */
export function buildEnvironment(r: THREE.WebGPURenderer, sky: number): THREE.Texture {
  if (envCache) return envCache;
  const s = new THREE.Scene();
  const panel = (w: number, h: number, c: number, k: number, x: number, y: number, z: number) => {
    const m = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide }); m.color.set(c).multiplyScalar(k);
    const e = new THREE.Mesh(new THREE.PlaneGeometry(w, h), m); e.position.set(x, y, z); e.lookAt(0, 0.5, 0); s.add(e);
  };
  const room = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide });
  const d = T.normalize(T.positionWorld) as N;
  room.colorNode = T.mix(T.mix(T.color(0xd6d2c8), T.color(0xcfd1cd), T.smoothstep(-0.3, 0.2, d.y)), T.color(0xe6ebee), T.smoothstep(0.2, 0.9, d.y)).mul(sky).mul(T.mix(T.float(0.68), T.float(1), T.smoothstep(0.9, -0.6, d.z)));
  s.add(new THREE.Mesh(new THREE.SphereGeometry(20, 32, 16), room));
  for (let i = 0; i < 3; i++) for (let j = 0; j < 2; j++) panel(1.9, 2.3, 0xf4f9ff, 7.5, -7.5 + i * 2.1, 2.4 + j * 2.5, -6.5 + i * 0.4);
  panel(5, 1.1, 0xfff6e8, 5, 1, 9, 1); panel(5, 1.1, 0xfff6e8, 4, 1, 9, -3);
  panel(1.4, 5, 0xffffff, 2.2, 9, 3, 1.5);
  const p = new THREE.PMREMGenerator(r as any);
  const t = p.fromScene(s as any, 0.02).texture; p.dispose();
  s.traverse((o) => { if (o instanceof THREE.Mesh) { o.geometry.dispose(); (o.material as THREE.Material).dispose(); } });
  return (envCache = t as unknown as THREE.Texture);
}
