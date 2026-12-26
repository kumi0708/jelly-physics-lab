import * as THREE from 'three/webgpu';
import { discard } from './discard';
import { T, type N } from './tsl';

export type Progress = (e: { loaded: number; total: number }) => void;

/**
 * ゼリーの光学処理で共有する描画先。
 * - backdrop: ゼリーを除いた不透明シーン。屈折で参照する
 * - thick: カメラから見た左右それぞれの厚み (R=左, G=右)
 * - sun: 太陽から見た厚み。台に落ちる色付きの影と集光に使う
 *
 * 厚みは「裏面の距離を足し、表面の距離を引く」加算合成で求めるので、
 * へこみや重なりがあっても光路の合計長になる。
 */
export class Optics {
  backdrop: THREE.RenderTarget;
  thick: THREE.RenderTarget;
  sun: THREE.RenderTarget;
  sunCam = new THREE.OrthographicCamera(-4.2, 4.2, 4.2, -4.2, 0.1, 20);
  sunDir = new THREE.Vector3(-0.52, 0.74, -0.42).normalize();
  sunMatrix: N;
  /** 左右の消散係数 (1/単位長) */
  sigma: N[] = [T.uniform(new THREE.Vector3(1, 1, 1)), T.uniform(new THREE.Vector3(1, 1, 1))];
  scatter: N[] = [T.uniform(0.2), T.uniform(0.2)];
  albedo: N[] = [T.uniform(new THREE.Color()), T.uniform(new THREE.Color())];
  /** 相手のゼリーのほうが奥にあれば 1 */
  otherBehind: N[] = [T.uniform(0), T.uniform(0)];
  private depthMats: THREE.NodeMaterial[];
  private scene = new THREE.Scene();

  constructor(caustic: number) {
    const half = { type: THREE.HalfFloatType, depthBuffer: false } as const;
    this.backdrop = new THREE.RenderTarget(4, 4, { type: THREE.HalfFloatType });
    this.backdrop.texture.generateMipmaps = true;
    this.backdrop.texture.minFilter = THREE.LinearMipmapLinearFilter;
    this.thick = new THREE.RenderTarget(4, 4, half);
    this.sun = new THREE.RenderTarget(caustic, caustic, half);
    this.sunCam.position.copy(this.sunDir).multiplyScalar(9);
    this.sunCam.lookAt(0, 0, 0);
    this.sunCam.updateMatrixWorld(true);
    this.sunMatrix = T.uniform(new THREE.Matrix4());
    this.depthMats = [0, 1].map((id) => {
      const m = new THREE.NodeMaterial();
      const ref = 6;
      const d = T.positionView.length().sub(ref).toVar();
      const s = T.select(T.frontFacing, d.negate(), d);
      m.fragmentNode = id ? T.vec4(0, s, 0, 0) : T.vec4(s, 0, 0, 0);
      m.side = THREE.DoubleSide; m.transparent = true; m.depthTest = false; m.depthWrite = false;
      m.blending = THREE.CustomBlending; m.blendEquation = THREE.AddEquation;
      m.blendSrc = THREE.OneFactor; m.blendDst = THREE.OneFactor; m.blendSrcAlpha = THREE.OneFactor; m.blendDstAlpha = THREE.OneFactor;
      return m;
    });
  }

  setJellies(geoms: THREE.BufferGeometry[]): void {
    this.scene.clear();
    geoms.forEach((g, i) => { const m = new THREE.Mesh(g, this.depthMats[i]); m.frustumCulled = false; this.scene.add(m); });
  }

  resize(w: number, h: number, scale: number): void {
    this.backdrop.setSize(Math.max(4, Math.round(w * scale)), Math.max(4, Math.round(h * scale)));
    this.thick.setSize(Math.max(4, Math.round(w * Math.min(1, scale * 1.4))), Math.max(4, Math.round(h * Math.min(1, scale * 1.4))));
  }

  render(r: THREE.WebGPURenderer, main: THREE.Scene, cam: THREE.PerspectiveCamera): void {
    const col = r.getClearColor(new THREE.Color() as any), al = r.getClearAlpha();
    cam.layers.disable(1); cam.layers.enable(2);
    r.setRenderTarget(this.backdrop); r.render(main, cam);
    cam.layers.enable(1); cam.layers.disable(2);
    r.setClearColor(0x000000, 0);
    r.setRenderTarget(this.thick); r.render(this.scene, cam);
    r.setRenderTarget(this.sun); r.render(this.scene, this.sunCam);
    r.setRenderTarget(null); r.setClearColor(col, al);
    this.sunMatrix.value.multiplyMatrices(this.sunCam.projectionMatrix, this.sunCam.matrixWorldInverse);
  }

  /** 各描画先で使うシェーダーを、画面を止めずに並列で用意する */
  compile(r: THREE.WebGPURenderer, main: THREE.Scene, cam: THREE.PerspectiveCamera, step: Progress): Promise<unknown> {
    // compileAsync は最初の await より前に描画対象を集めるので、レイヤーと描画先は呼び出し直後に戻してよい
    const run = (t: THREE.RenderTarget, s: THREE.Scene, c: THREE.Camera) => { r.setRenderTarget(t); const p = r.compileAsync(s, c as any, null as any, step as any); r.setRenderTarget(null); return p; };
    cam.layers.disable(1); cam.layers.enable(2); const a = run(this.backdrop, main, cam); cam.layers.enable(1); cam.layers.disable(2);
    return a.then(() => run(this.thick, this.scene, cam)).then(() => run(this.sun, this.scene, this.sunCam));
  }

  dispose(): void { discard(this.scene); this.backdrop.dispose(); this.thick.dispose(); this.sun.dispose(); this.depthMats.forEach((m) => m.dispose()); }

  /** ワールド座標に届く太陽光の透過率。ゼリーの色が付き、薄い縁の内側では集光で明るくなる */
  sunlight = T.Fn(([wp]: [N]) => {
    const p = this.sunMatrix.mul(T.vec4(wp, 1)).toVar();
    const uv = T.vec2(p.x.mul(0.5).add(0.5), p.y.mul(-0.5).add(0.5)).toVar();
    const e = 0.006;
    const tx = (o: N) => T.texture(this.sun.texture, uv.add(o)).xy;
    const c = tx(T.vec2(0, 0)).toVar();
    const ring = tx(T.vec2(e, 0)).add(tx(T.vec2(-e, 0))).add(tx(T.vec2(0, e))).add(tx(T.vec2(0, -e))).mul(0.25).toVar();
    const wide = tx(T.vec2(e * 2.6, e * 2.6)).add(tx(T.vec2(-e * 2.6, e * 2.6))).add(tx(T.vec2(e * 2.6, -e * 2.6))).add(tx(T.vec2(-e * 2.6, -e * 2.6))).mul(0.25).toVar();
    const t = c.add(ring).add(wide).div(3).max(0).toVar();
    const trans = T.exp(this.sigma[0].mul(t.x).add(this.sigma[1].mul(t.y)).negate())
      .mul(T.exp(t.x.mul(this.scatter[0]).add(t.y.mul(this.scatter[1])).mul(-0.55)));
    // 厚みが凸に変わる場所はレンズのように光を集める
    const lap = ring.sub(wide).toVar();
    const clear = T.vec2(T.exp(this.scatter[0].mul(-1.2)), T.exp(this.scatter[1].mul(-1.2)));
    const focus = T.dot(lap.clamp(-0.05, 0.16).mul(clear), T.vec2(1, 1)).mul(9).toVar();
    const covered = T.smoothstep(0.02, 0.25, t.x.add(t.y));
    const base = T.mix(T.vec3(1), trans.mul(0.82), covered);
    return base.mul(focus.mul(covered).add(1).clamp(0.55, 2.8));
  });
}
