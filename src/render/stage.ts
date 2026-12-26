import * as THREE from 'three/webgpu';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { dof } from 'three/addons/tsl/display/DepthOfFieldNode.js';
import { fxaa } from 'three/addons/tsl/display/FXAANode.js';
import type { QualityId } from '../physics/presets';
import type { World } from '../physics/world';
import { ClothView } from './clothView';
import { discard, guardCompile, whenIdle } from './discard';
import { JellyView } from './jellyView';
import { buildEnvironment, Lab, LabMaterials } from './lab';
import { Optics, type Progress } from './optics';
import { RENDER_QUALITY, type RenderQuality } from './quality';
import { RigView } from './rigView';
import { T } from './tsl';

/** レンダラー・シーン・後処理をまとめる。物理の状態は World ミラーを読むだけで書き換えない */
export class Stage {
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(33, 1, 0.1, 60);
  optics!: Optics;
  jellies: JellyView[] = [];
  cloth!: ClothView;
  rig!: RigView;
  lab!: Lab;
  q: RenderQuality;
  private pipe!: THREE.RenderPipeline;
  private disposables: { dispose(): void }[] = [];
  private sun = new THREE.DirectionalLight(0xfff3e0, 2.5);
  private focus = T.uniform(5);
  private w = 0;
  private h = 0;
  private dpr = 1;

  constructor(public renderer: THREE.WebGPURenderer, quality: QualityId) {
    this.q = RENDER_QUALITY[quality];
    renderer.toneMapping = THREE.NeutralToneMapping;
    renderer.toneMappingExposure = 0.98;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.setClearColor(0xe9e8e2, 1);
    this.build();
  }

  get backend(): string { return (this.renderer.backend as any).isWebGPUBackend ? 'WebGPU' : 'WebGL 2'; }

  private build(): void {
    const { scene } = this;
    this.optics = new Optics(this.q.caustic);
    scene.environment = buildEnvironment(this.renderer, 0.95);
    scene.environmentIntensity = 0.66;
    this.sun.position.copy(this.optics.sunDir).multiplyScalar(9);
    this.sun.castShadow = true;
    const c = this.sun.shadow.camera; c.left = -4.6; c.right = 4.6; c.top = 4.6; c.bottom = -4.6; c.near = 1; c.far = 18;
    this.sun.shadow.mapSize.setScalar(this.q.shadow); this.sun.shadow.bias = -0.0004; this.sun.shadow.normalBias = 0.02; this.sun.shadow.radius = 3.2;
    scene.add(this.sun, this.sun.target);
    const fill = new THREE.DirectionalLight(0xdcebff, 0.35); fill.position.set(3, 4, 6); scene.add(fill);
    const mats = new LabMaterials(this.optics);
    this.lab = new Lab(scene, mats);
    this.rig = new RigView(scene, mats);
    this.cloth = new ClothView(scene, this.optics);
    this.jellies = [new JellyView(0, this.optics, scene, this.q), new JellyView(1, this.optics, scene, this.q)];
    this.optics.setJellies(this.jellies.map((j) => j.geometry));
    scene.traverse((o) => { if (o instanceof THREE.Light) o.layers.enableAll(); });
    this.sun.shadow.camera.layers.set(0);
    this.camera.layers.enable(1);
    this.setupPost();
  }

  private pass: any;
  private setupPost(): void {
    this.pipe = new THREE.RenderPipeline(this.renderer);
    const p = T.pass(this.scene, this.camera, { samples: this.q.samples });
    this.disposables.push(p); this.pass = p;
    let c = p.getTextureNode();
    if (this.q.dof) { const d = dof(c, p.getViewZNode(), this.focus, T.uniform(4.2), T.uniform(1.6)) as any; this.disposables.push(d); c = d; }
    let out: any = c;
    if (this.q.bloom) { const b = bloom(c, 0.12, 0.5, 1.2) as any; this.disposables.push(b); out = c.add(b); }
    // 周辺減光
    const v = T.screenUV.sub(0.5).length();
    out = T.vec4(out.rgb.mul(T.float(1).sub(T.smoothstep(0.42, 0.95, v).mul(0.3))), 1);
    if (this.q.samples === 0) { this.pipe.outputColorTransform = false; const r = T.rtt(T.renderOutput(out)) as any; this.disposables.push(r); out = fxaa(r); }
    this.pipe.outputNode = out;
  }

  /** 物理ワールドを作り直したあとに形状を合わせる */
  rebuild(w: World): void {
    this.jellies.forEach((j, i) => { j.rebuild(w); j.setParams(w.jelly[i]); });
    this.cloth.rebuild(w); this.rig.rebuild(w);
    this.lab.m.benchTint.value = w.exp.id === 'slope' ? 0 : 1;
  }

  /**
   * いまの場面に必要なシェーダーを非同期で用意する。
   * 同期的に描き始めると、初めて開いた端末ではコンパイルの間ずっと画面が固まる (iOS で顕著)。
   */
  compile(w: World, onProgress: (ratio: number) => void = () => {}): Promise<void> { return guardCompile(this.compileAll(w, onProgress)); }
  private async compileAll(w: World, onProgress: (ratio: number) => void): Promise<void> {
    // 布は後から掛けられるので、外れているときも一緒に用意しておく
    this.cloth.group.visible = !!w.cloth;
    let part = 0; const step: Progress = (e) => onProgress(Math.min(1, (part + e.loaded / Math.max(1, e.total)) / 2));
    await this.optics.compile(this.renderer, this.scene, this.camera, step); part = 1;
    await this.pass.compileAsync(this.renderer);
    onProgress(1);
  }

  sync(w: World): void { this.jellies.forEach((j) => j.update(w)); this.cloth.update(w); this.rig.update(w); }

  resize(w: number, h: number, scale: number): void {
    const dpr = Math.min(window.devicePixelRatio || 1, this.q.maxDpr) * scale;
    if (w === this.w && h === this.h && dpr === this.dpr) return;
    this.w = w; this.h = h; this.dpr = dpr;
    this.renderer.setPixelRatio(dpr); this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    // 縦長の画面では 2 個とも収まるように画角を広げる
    this.camera.fov = Math.min(74, w / h < 1.25 ? (2 * Math.atan((Math.tan((33 * Math.PI) / 360) * 1.25) / (w / h)) * 180) / Math.PI : 33);
    this.camera.updateProjectionMatrix();
    this.optics.resize(w * dpr, h * dpr, this.q.backdrop);
  }

  render(w: World, target: THREE.Vector3): void {
    const d = w.bodies.map((b) => { const k = (b.offset + b.topo.topCenter[0]) * 3; return this.camera.position.distanceTo(tmp.set(w.x[k], w.x[k + 1], w.x[k + 2])); });
    this.optics.otherBehind[0].value = d[1] > d[0] ? 1 : 0; this.optics.otherBehind[1].value = d[0] > d[1] ? 1 : 0;
    this.focus.value = this.camera.position.distanceTo(target);
    this.optics.render(this.renderer, this.scene, this.camera);
    this.pipe.render();
  }

  dispose(): void { whenIdle(() => this.free()); }
  private free(): void {
    this.pipe.dispose(); this.disposables.forEach((d) => d.dispose?.());
    const mats = new Set<THREE.Material>(), tex = new Set<THREE.Texture>();
    this.scene.traverse((o) => { if ((o as THREE.Mesh).material) mats.add((o as THREE.Mesh).material as THREE.Material); });
    discard(this.scene);
    for (const m of mats) { for (const v of Object.values(m)) if (v instanceof THREE.Texture && !v.userData.shared) tex.add(v); m.dispose(); }
    tex.forEach((t) => t.dispose());
    this.lab.scope.texture.dispose(); this.optics.dispose(); this.sun.dispose();
  }
}
const tmp = new THREE.Vector3();
