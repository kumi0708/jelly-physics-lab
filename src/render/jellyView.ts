import * as THREE from 'three/webgpu';
import { BIND_K, buildVisualMesh, mlsBind, type VisualMesh } from '../physics/jellyMesh';
import type { BodyId, JellyParams } from '../physics/types';
import type { World } from '../physics/world';
import type { Optics } from './optics';
import type { RenderQuality } from './quality';
import { T, type N } from './tsl';

/** 1 個のゼリーの描画。物理節点から MLS で滑らかな表面を作り、独自の光学モデルで塗る */
export class JellyView {
  mesh: THREE.Mesh;
  bubbles: THREE.InstancedMesh;
  geometry = new THREE.BufferGeometry();
  private vm!: VisualMesh;
  private pos!: Float32Array;
  private nor!: Float32Array;
  private bub = { idx: new Uint16Array(0), w: new Float32Array(0), r: new Float32Array(0), n: 0 };
  private uIor = T.uniform(1.36);
  private uBump = T.uniform(1);
  private m4 = new THREE.Matrix4();

  constructor(private id: BodyId, private optics: Optics, scene: THREE.Scene, private q: RenderQuality) {
    this.mesh = new THREE.Mesh(this.geometry, this.material());
    this.mesh.frustumCulled = false; this.mesh.layers.set(1); this.mesh.renderOrder = 5;
    const bm = new THREE.MeshPhysicalNodeMaterial({ transparent: true, roughness: 0.05, color: 0xffffff, depthWrite: false });
    const fr = T.pow(T.float(1).sub(T.abs(T.dot(T.normalView, T.positionViewDirection))), 1.6);
    bm.opacityNode = fr.mul(0.85).add(0.08);
    bm.emissiveNode = T.vec3(fr.mul(0.55));
    this.bubbles = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1, 2), bm, 128);
    this.bubbles.layers.set(2); this.bubbles.frustumCulled = false;
    scene.add(this.mesh, this.bubbles);
  }

  /** 物理トポロジーが変わったときに表面を作り直す */
  rebuild(w: World): void {
    const topo = w.bodies[this.id].topo;
    this.vm = buildVisualMesh(topo, this.q.meshU, this.q.meshV);
    const n = this.vm.vertexCount;
    this.pos = new Float32Array(n * 3); this.nor = new Float32Array(n * 3);
    this.geometry.dispose();
    const g = this.geometry;
    g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute('normal', new THREE.BufferAttribute(this.nor, 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute('restPos', new THREE.BufferAttribute(this.vm.rest, 3));
    g.setIndex(new THREE.BufferAttribute(this.vm.indices, 1));
    this.makeBubbles(w);
    this.update(w);
  }

  private makeBubbles(w: World): void {
    const topo = w.bodies[this.id].topo;
    let seed = 7 + this.id * 101;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    const pts: number[] = [], rad: number[] = [];
    // 節点どうしの内分点から選べば必ず内部に入る
    while (rad.length < this.q.bubbles) {
      const t = Math.floor(rnd() * topo.tetVol.length);
      const a = [rnd(), rnd(), rnd(), rnd()], s = a[0] + a[1] + a[2] + a[3];
      const p = [0, 0, 0];
      for (let k = 0; k < 4; k++) for (let c = 0; c < 3; c++) p[c] += (topo.rest[topo.tets[t * 4 + k] * 3 + c] * a[k]) / s;
      pts.push(...p); rad.push(0.0045 + 0.016 * Math.pow(rnd(), 3));
    }
    const b = mlsBind(topo.rest, topo.nodeCount, new Float32Array(pts), rad.length, topo.spacing * 2.3);
    this.bub = { ...b, r: new Float32Array(rad), n: rad.length };
    this.bubbles.count = rad.length;
  }

  setParams(p: JellyParams): void {
    const c = new THREE.Color(p.color);
    // 1 単位ほどの厚みで見える色が指定色になるように消散係数を決める
    const k = 1.12 + p.opacity * 0.7;
    const f = (v: number) => -Math.log(Math.min(0.985, Math.max(0.012, v))) * k;
    this.optics.sigma[this.id].value.set(f(c.r), f(c.g), f(c.b));
    this.optics.scatter[this.id].value = 0.07 + 14 * Math.pow(p.opacity, 2.3);
    const al = c.clone(); const hsl = { h: 0, s: 0, l: 0 }; al.getHSL(hsl);
    al.setHSL(hsl.h, hsl.s * 0.92, Math.min(0.86, hsl.l * 1.02 + 0.03));
    this.optics.albedo[this.id].value.copy(al);
    this.uIor.value = p.ior;
    (this.mesh.material as THREE.MeshPhysicalNodeMaterial).ior = Math.max(1.05, p.ior);
    (this.mesh.material as THREE.MeshPhysicalNodeMaterial).roughness = 0.07 + p.opacity * 0.16;
    this.uBump.value = 0.7 + p.opacity * 0.8;
  }

  update(w: World): void {
    const off = w.bodies[this.id].offset, { x } = w, { bindIdx, bindW, indices, vertexCount: n } = this.vm, { pos, nor } = this;
    for (let v = 0, k = 0; v < n; v++) {
      let a = 0, b = 0, c = 0;
      for (let e = k + BIND_K; k < e; k++) { const i = (bindIdx[k] + off) * 3, q = bindW[k]; a += x[i] * q; b += x[i + 1] * q; c += x[i + 2] * q; }
      pos[v * 3] = a; pos[v * 3 + 1] = b; pos[v * 3 + 2] = c;
    }
    smoothNormals(pos, indices, nor);
    this.geometry.attributes.position.needsUpdate = true; this.geometry.attributes.normal.needsUpdate = true;
    const s = w.bodies[this.id].size, { idx, w: bw, r } = this.bub;
    for (let v = 0, k = 0; v < this.bub.n; v++) {
      let a = 0, b = 0, c = 0;
      for (let e = k + BIND_K; k < e; k++) { const i = (idx[k] + off) * 3, q = bw[k]; a += x[i] * q; b += x[i + 1] * q; c += x[i + 2] * q; }
      this.m4.makeScale(r[v] * s, r[v] * s, r[v] * s).setPosition(a, b, c);
      this.bubbles.setMatrixAt(v, this.m4);
    }
    this.bubbles.instanceMatrix.needsUpdate = true;
  }

  private material(): THREE.MeshPhysicalNodeMaterial {
    const o = this.optics, id = this.id, other = 1 - id;
    const m = new THREE.MeshPhysicalNodeMaterial({ color: 0x000000, roughness: 0.07, metalness: 0, clearcoat: 0.6, clearcoatRoughness: 0.03, envMapIntensity: 1.5 });
    const rest = T.varying(T.attribute('restPos', 'vec3')) as N;

    // 表面の微細な凹凸。変形に付いて動くよう静止座標で評価する
    const bumpH = (p: N) => T.mx_noise_float(p.mul(9)).mul(0.0045).add(T.mx_noise_float(p.mul(34)).mul(0.0011));
    const h = bumpH(rest).mul(this.uBump).toVar();
    const dx = T.dFdx(T.positionView), dy = T.dFdy(T.positionView);
    const n0 = T.normalize(T.normalView);
    const r1 = T.cross(dy, n0), r2 = T.cross(n0, dx), det = T.dot(dx, r1);
    const grad = T.sign(det).mul(T.dFdx(h).mul(r1).add(T.dFdy(h).mul(r2)));
    const bumped = T.normalize(T.abs(det).add(1e-9).mul(n0).sub(grad));
    m.normalNode = bumped;

    const interior = T.Fn(() => {
      // 屈折には大きなうねりだけを使い、細かな凹凸は表面のつやだけに効かせる
      const nrm = T.normalize(T.mix(n0, bumped, 0.22)).toVar(), V = T.positionViewDirection.toVar();
      const nv = T.clamp(T.dot(nrm, V), 0, 1).toVar();
      const th2 = T.texture(o.thick.texture, T.screenUV).toVar();
      const t = (id ? th2.y : th2.x).max(0.015).toVar();
      const dir = T.refract(V.negate(), nrm, T.float(1).div(this.uIor)).toVar();
      const exit = T.positionView.add(dir.mul(t.mul(0.92))).toVar();
      const clip = T.cameraProjectionMatrix.mul(T.vec4(exit, 1)).toVar();
      const ndc = clip.xy.div(clip.w);
      const uv = T.vec2(ndc.x.mul(0.5).add(0.5), ndc.y.mul(-0.5).add(0.5)).clamp(0.002, 0.998).toVar();
      const sc = o.scatter[id], lod = T.clamp(sc.mul(t).mul(1.1).add(0.35), 0, 6);
      // 波長ごとにわずかに屈折をずらす (分散)
      const shift = uv.sub(T.screenUV).mul(0.035);
      const bg = T.vec3(
        T.texture(o.backdrop.texture, uv.sub(shift)).level(lod).r,
        T.texture(o.backdrop.texture, uv).level(lod).g,
        T.texture(o.backdrop.texture, uv.add(shift)).level(lod).b,
      ).toVar();
      // 奥にもう 1 個のゼリーがあれば、その吸収と散乱を先に重ねる
      const to = (other ? T.texture(o.thick.texture, uv).y : T.texture(o.thick.texture, uv).x).max(0).mul(o.otherBehind[id]).toVar();
      const oScat = T.float(1).sub(T.exp(to.mul(o.scatter[other]).negate()));
      bg.assign(T.mix(bg.mul(T.exp(o.sigma[other].mul(to).negate())), o.albedo[other].mul(0.75), oScat));

      const sun = T.cameraViewMatrix.mul(T.vec4(T.vec3(o.sunDir.x, o.sunDir.y, o.sunDir.z), 0)).xyz.toVar();
      const up = T.cameraViewMatrix.mul(T.vec4(0, 1, 0, 0)).xyz.toVar();
      const absorb = T.exp(o.sigma[id].mul(t).negate()).toVar();
      const alb = o.albedo[id];

      // 単純な多重散乱近似: 巻き込み拡散 + 背面からの透過
      const wrap = T.clamp(T.dot(nrm, sun).mul(0.55).add(0.45), 0, 1);
      const sky = T.dot(nrm, up).mul(0.3).add(0.72);
      const back = T.pow(T.clamp(T.dot(V, sun.add(nrm.mul(0.35)).negate()), 0, 1), 2.2).mul(T.exp(t.mul(-0.7)));
      const scatterCol = alb.mul(wrap.mul(1.25).add(sky.mul(0.62)).add(back.mul(1.6)));
      const amount = T.float(1).sub(T.exp(sc.mul(t).negate()));

      // 透明なゼリーの内側で集まる光: 光源と反対側の縁が明るく染まる
      const inner = T.pow(T.clamp(T.dot(nrm, sun.negate()).mul(0.5).add(0.5), 0, 1), 2.4);
      const rim = T.pow(T.float(1).sub(nv), 1.5);
      const glow = T.pow(alb, T.vec3(0.8)).mul(inner.mul(0.2).add(rim.mul(inner).mul(0.75)));

      const col = T.mix(bg.mul(absorb).add(glow.mul(T.exp(t.mul(-0.5)))), scatterCol, amount);
      const f0 = T.pow(this.uIor.sub(1).div(this.uIor.add(1)), 2);
      const fres = f0.add(T.float(1).sub(f0).mul(T.pow(T.float(1).sub(nv), 5)));
      return col.mul(T.float(1).sub(fres));
    })();
    m.emissiveNode = interior;
    return m;
  }
}

/** 面積重み付きの頂点法線 */
export function smoothNormals(p: Float32Array, idx: ArrayLike<number>, out: Float32Array): void {
  out.fill(0);
  for (let t = 0; t < idx.length; t += 3) {
    const a = idx[t] * 3, b = idx[t + 1] * 3, c = idx[t + 2] * 3;
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    out[a] += x; out[a + 1] += y; out[a + 2] += z;
    out[b] += x; out[b + 1] += y; out[b + 2] += z;
    out[c] += x; out[c + 1] += y; out[c + 2] += z;
  }
  for (let i = 0; i < out.length; i += 3) {
    const l = Math.sqrt(out[i] * out[i] + out[i + 1] * out[i + 1] + out[i + 2] * out[i + 2]) || 1;
    out[i] /= l; out[i + 1] /= l; out[i + 2] /= l;
  }
}
