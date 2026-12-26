import * as THREE from 'three/webgpu';
import type { World } from '../physics/world';
import { smoothNormals } from './jellyView';
import type { Optics } from './optics';
import { discard } from './discard';
import { T, type N } from './tsl';

/** 布の初期色 (生成りのリネン) */
export const CLOTH_COLOR = '#efe9dc';

/** 布 (厚みのある両面) とネット (ひもの集まり) の描画 */
export class ClothView {
  group = new THREE.Group();
  /** ピッキング用。ネットのときは null */
  mesh: THREE.Mesh | null = null;
  private strands: THREE.InstancedMesh | null = null;
  private knots: THREE.InstancedMesh | null = null;
  private pos = new Float32Array(0);
  private nor = new Float32Array(0);
  private one = new Float32Array(0);
  private oneN = new Float32Array(0);
  private fine: { nx: number; nz: number; tris: Uint32Array } | null = null;
  private tris: Uint32Array = new Uint32Array(0);
  private mat: THREE.MeshPhysicalNodeMaterial;
  private cord: THREE.MeshPhysicalNodeMaterial;
  /** 地の色と、細い目盛り・太い目盛りの色 */
  private tone = { base: T.uniform(new THREE.Color()), thin: T.uniform(new THREE.Color()), thick: T.uniform(new THREE.Color()) };

  constructor(scene: THREE.Scene, optics: Optics) {
    scene.add(this.group);
    this.mat = new THREE.MeshPhysicalNodeMaterial({ side: THREE.DoubleSide, roughness: 0.86, sheen: 0.5, sheenRoughness: 0.6, sheenColor: new THREE.Color(0xfff4e2) });
    const uv = T.varying(T.attribute('sheetUv', 'vec2')) as N;
    // 方眼を織り込んだ実験用リネン。目盛りの歪みがそのまま変形の目安になる
    const line = (s: number, w: number) => {
      const g = T.abs(T.fract(uv.div(s).sub(0.5)).sub(0.5)).mul(s).toVar();
      const aa = T.fwidth(uv).mul(0.8).add(1e-5);
      const e = T.vec2(1).sub(T.smoothstep(T.vec2(w).sub(aa), T.vec2(w).add(aa), g));
      return T.max(e.x, e.y);
    };
    const weave = T.sin(uv.x.mul(520)).mul(T.sin(uv.y.mul(520))).mul(T.float(1).sub(T.smoothstep(0.004, 0.014, T.fwidth(uv).x)));
    const base = T.mix(this.tone.base, this.tone.base.mul(T.vec3(0.88, 0.86, 0.81)), weave.mul(0.5).add(0.5).mul(0.5));
    const c1 = T.mix(base, this.tone.thin, line(0.1, 0.0022).mul(0.55));
    this.mat.colorNode = T.mix(c1, this.tone.thick, line(0.5, 0.005).mul(0.85));
    // 薄い布を抜けてくる逆光
    const sun = T.vec3(optics.sunDir.x, optics.sunDir.y, optics.sunDir.z);
    const thru = T.clamp(T.dot(T.normalWorld, sun).negate(), 0, 1);
    this.mat.emissiveNode = T.vec3(1, 0.93, 0.8).mul(thru.mul(0.16)).mul(this.mat.colorNode);
    this.cord = new THREE.MeshPhysicalNodeMaterial({ color: 0xf2ede2, roughness: 0.6, clearcoat: 0.2 });
    const twist = T.sin(T.positionLocal.y.mul(26).add(T.atan(T.positionLocal.z, T.positionLocal.x).mul(2)));
    this.cord.colorNode = T.mix(this.tone.base, this.tone.thick, T.smoothstep(0.55, 0.9, twist));
    this.setColor(CLOTH_COLOR);
  }

  /** 布とネットの色を変える。目盛りは、明るい布では濃く、暗い布では淡くして読めるようにする */
  setColor(hex: string): void {
    const { base, thin, thick } = this.tone, c: THREE.Color = base.value.set(hex), L = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
    if (hex === CLOTH_COLOR) { thin.value.set(0x86b5b8); thick.value.set(0x2f7f86); }
    else if (L > 0.16) { thin.value.copy(c).multiplyScalar(0.5); thick.value.copy(c).multiplyScalar(0.2); }
    else { const w = new THREE.Color(1, 1, 1); thin.value.copy(c).lerp(w, 0.3); thick.value.copy(c).lerp(w, 0.62); }
    this.mat.sheenColor.set(0xfff4e2).lerp(c, hex === CLOTH_COLOR ? 0 : 0.7);
  }

  rebuild(w: World): void {
    discard(this.group);
    this.group.clear(); this.mesh = this.strands = this.knots = null;
    const c = w.cloth;
    if (!c) return;
    if (c.spec.kind === 'net') {
      const n = c.strands.length / 2;
      const cyl = new THREE.CylinderGeometry(1, 1, 1, 7, 1, true);
      this.strands = new THREE.InstancedMesh(cyl, this.cord, n);
      this.knots = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1, 1), new THREE.MeshPhysicalNodeMaterial({ roughness: 0.6, colorNode: this.tone.base }), c.count);
      for (const m of [this.strands, this.knots]) { m.castShadow = m.receiveShadow = true; m.frustumCulled = false; this.group.add(m); }
    } else {
      this.fine = c.spec.kind === 'sheet' ? upsample(c.nx, c.nz) : null;
      const n = this.fine ? this.fine.nx * this.fine.nz : c.count, tris = this.fine?.tris ?? c.tris, F = tris.length / 3;
      this.tris = tris;
      // 表と裏をそれぞれ厚みの半分だけずらし、縁を帯でつなぐ
      this.one = new Float32Array(n * 3); this.oneN = new Float32Array(n * 3);
      this.pos = new Float32Array(n * 6); this.nor = new Float32Array(n * 6);
      const uv = new Float32Array(n * 4);
      for (let i = 0; i < n; i++) for (const o of [0, n]) {
        const f = this.fine;
        uv[(i + o) * 2] = f ? ((i % f.nx) / (f.nx - 1) - 0.5) * c.spec.width : c.rest[i * 3] - c.spec.center[0];
        uv[(i + o) * 2 + 1] = f ? (Math.floor(i / f.nx) / (f.nz - 1) - 0.5) * c.spec.depth : c.rest[i * 3 + 2] - c.spec.center[2];
      }
      const idx: number[] = [], edges = new Map<string, [number, number]>();
      for (let t = 0; t < F; t++) {
        const [a, b, d] = [tris[t * 3], tris[t * 3 + 1], tris[t * 3 + 2]];
        idx.push(a, b, d, a + n, d + n, b + n);
        for (const [p, q] of [[a, b], [b, d], [d, a]]) { const r = `${q},${p}`; if (edges.has(r)) edges.delete(r); else edges.set(`${p},${q}`, [p, q]); }
      }
      for (const [p, q] of edges.values()) idx.push(p, p + n, q, q, p + n, q + n);
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
      g.setAttribute('normal', new THREE.BufferAttribute(this.nor, 3).setUsage(THREE.DynamicDrawUsage));
      g.setAttribute('sheetUv', new THREE.BufferAttribute(uv, 2));
      g.setIndex(idx);
      this.mesh = new THREE.Mesh(g, this.mat);
      this.mesh.castShadow = this.mesh.receiveShadow = true; this.mesh.frustumCulled = false;
      this.group.add(this.mesh);
    }
    this.update(w);
  }

  private m = new THREE.Matrix4();
  private qv = new THREE.Quaternion();
  private d = new THREE.Vector3();
  private s = new THREE.Vector3();
  private c = new THREE.Vector3();
  private up = new THREE.Vector3(0, 1, 0);

  update(w: World): void {
    const c = w.cloth;
    this.group.visible = !!c && w.clothActive;
    if (!c || !w.clothActive) return;
    const o = w.clothOffset * 3, { x } = w;
    if (this.mesh) {
      const n = this.one.length / 3, th = c.thickness * 0.55;
      const src = x.subarray(o, o + c.count * 3);
      if (this.fine) refine(src, c.nx, c.nz, this.one); else this.one.set(src);
      smoothNormals(this.one, this.tris, this.oneN);
      for (let i = 0; i < n * 3; i++) {
        const p = this.one[i], q = this.oneN[i];
        this.pos[i] = p + q * th; this.nor[i] = q; this.pos[i + n * 3] = p - q * th; this.nor[i + n * 3] = -q;
      }
      this.mesh.geometry.attributes.position.needsUpdate = true; this.mesh.geometry.attributes.normal.needsUpdate = true;
    } else if (this.strands && this.knots) {
      const r = c.thickness * 0.95;
      for (let e = 0; e < c.strands.length / 2; e++) {
        const a = c.strands[e * 2] * 3 + o, b = c.strands[e * 2 + 1] * 3 + o;
        this.d.set(x[b] - x[a], x[b + 1] - x[a + 1], x[b + 2] - x[a + 2]);
        const l = this.d.length();
        this.qv.setFromUnitVectors(this.up, this.d.divideScalar(l || 1));
        this.c.set((x[a] + x[b]) / 2, (x[a + 1] + x[b + 1]) / 2, (x[a + 2] + x[b + 2]) / 2);
        this.strands.setMatrixAt(e, this.m.compose(this.c, this.qv, this.s.set(r, l, r)));
      }
      for (let i = 0; i < c.count; i++) {
        this.knots.setMatrixAt(i, this.m.makeScale(r * 1.02, r * 1.02, r * 1.02).setPosition(x[i * 3 + o], x[i * 3 + o + 1], x[i * 3 + o + 2]));
      }
      this.strands.instanceMatrix.needsUpdate = true; this.knots.instanceMatrix.needsUpdate = true;
    }
  }
}

/** 物理格子の 2 倍の細かさを持つ描画格子。粒子数を増やさずに折り目を滑らかにする */
function upsample(nx: number, nz: number): { nx: number; nz: number; tris: Uint32Array } {
  const X = nx * 2 - 1, Z = nz * 2 - 1, t: number[] = [];
  for (let j = 0; j < Z - 1; j++) for (let i = 0; i < X - 1; i++) { const a = j * X + i, c = a + X; if ((i + j) & 1) t.push(a, c, a + 1, a + 1, c, c + 1); else t.push(a, c, c + 1, a, c + 1, a + 1); }
  return { nx: X, nz: Z, tris: new Uint32Array(t) };
}
/** 4 点補間 (−1, 9, 9, −1)/16。元の粒子位置は必ず通る */
function refine(s: Float32Array, nx: number, nz: number, out: Float32Array): void {
  const X = nx * 2 - 1, Z = nz * 2 - 1;
  for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) for (let c = 0; c < 3; c++) out[(j * 2 * X + i * 2) * 3 + c] = s[(j * nx + i) * 3 + c];
  const mid = (o: number, st: number, k: number, n: number) => {
    const a = o - st, b = o + st, p = k > 0 ? o - 3 * st : -1, q = k < n - 2 ? o + 3 * st : -1;
    for (let c = 0; c < 3; c++) {
      const A = out[a * 3 + c], B = out[b * 3 + c], P = p >= 0 ? out[p * 3 + c] : 2 * A - B, Q = q >= 0 ? out[q * 3 + c] : 2 * B - A;
      out[o * 3 + c] = (9 * (A + B) - P - Q) / 16;
    }
  };
  for (let j = 0; j < Z; j += 2) for (let i = 0; i < nx - 1; i++) mid(j * X + i * 2 + 1, 1, i, nx);
  for (let i = 0; i < X; i++) for (let j = 0; j < nz - 1; j++) mid((j * 2 + 1) * X + i, X, j, nz);
}
