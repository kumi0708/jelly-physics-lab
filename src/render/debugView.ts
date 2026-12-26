import * as THREE from 'three/webgpu';
import type { ContactPoint } from '../physics/contacts';
import { tetVolume } from '../physics/jellyMesh';
import type { World } from '../physics/world';

export const DEBUG_LAYERS = {
  wire: 'ワイヤーフレーム', mesh: '物理メッシュ', tets: '四面体', particles: 'パーティクル', constraints: '拘束条件',
  contacts: '衝突点', normals: '接触法線', velocity: '速度ベクトル', strain: 'ひずみ分布', volume: '体積誤差', com: '重心', tension: '布の張力',
} as const;
export type DebugLayer = keyof typeof DEBUG_LAYERS;

const MAX_SEG = 90000, MAX_DOT = 9000;

/** 物理の内部状態を重ねて描く。毎フレーム、実際のシミュレーション値から作り直す */
export class DebugView {
  on = new Set<DebugLayer>();
  private lines: THREE.LineSegments;
  private dots: THREE.InstancedMesh;
  private surf: THREE.Mesh;
  private lp = new Float32Array(MAX_SEG * 6);
  private lc = new Float32Array(MAX_SEG * 6);
  private n = 0;
  private d = 0;
  private sp = new Float32Array(0);
  private sc = new Float32Array(0);
  private topoKey: unknown = null;
  private trail: [number[], number[]] = [[], []];
  private m = new THREE.Matrix4();
  private c = new THREE.Color();

  constructor(scene: THREE.Scene) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(this.lp, 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute('color', new THREE.BufferAttribute(this.lc, 3).setUsage(THREE.DynamicDrawUsage));
    this.lines = new THREE.LineSegments(g, new THREE.LineBasicNodeMaterial({ vertexColors: true, depthTest: false, transparent: true, opacity: 0.85 }));
    this.dots = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1, 1), new THREE.MeshBasicNodeMaterial({ depthTest: false, transparent: true }), MAX_DOT);
    this.dots.setColorAt(0, this.c);
    this.surf = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicNodeMaterial({ vertexColors: true }));
    for (const o of [this.lines, this.dots, this.surf]) { o.frustumCulled = false; o.layers.set(1); o.renderOrder = 20; o.visible = false; scene.add(o); }
    this.surf.renderOrder = 4;
  }

  private seg(ax: number, ay: number, az: number, bx: number, by: number, bz: number, r: number, g: number, b: number): void {
    if (this.n >= MAX_SEG) return;
    const o = this.n++ * 6, { lp, lc } = this;
    lp[o] = ax; lp[o + 1] = ay; lp[o + 2] = az; lp[o + 3] = bx; lp[o + 4] = by; lp[o + 5] = bz;
    lc[o] = lc[o + 3] = r; lc[o + 1] = lc[o + 4] = g; lc[o + 2] = lc[o + 5] = b;
  }
  private dot(x: number, y: number, z: number, r: number, cr: number, cg: number, cb: number): void {
    if (this.d >= MAX_DOT) return;
    this.dots.setMatrixAt(this.d, this.m.makeScale(r, r, r).setPosition(x, y, z));
    this.dots.setColorAt(this.d++, this.c.setRGB(cr, cg, cb));
  }

  /** 表面そのものを塗る表示のときはゼリーの描画を隠す */
  get hidesJelly(): boolean { return this.on.has('strain'); }
  get hidesCloth(): boolean { return this.on.has('tension') || this.on.has('constraints'); }

  update(w: World, geoms: THREE.BufferGeometry[]): void {
    const { on } = this, { x, v } = w;
    this.n = this.d = 0;
    const active = on.size > 0;
    this.lines.visible = this.dots.visible = active; this.surf.visible = on.has('strain');
    if (!active) { this.trail = [[], []]; return; }

    if (on.has('wire')) for (const g of geoms) {
      const p = g.attributes.position.array as Float32Array, ix = g.index!.array;
      for (let t = 0; t < ix.length; t += 6) { const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3; this.seg(p[a], p[a + 1], p[a + 2], p[b], p[b + 1], p[b + 2], 0.1, 0.25, 0.3); this.seg(p[a], p[a + 1], p[a + 2], p[c], p[c + 1], p[c + 2], 0.1, 0.25, 0.3); }
    }
    w.bodies.forEach((b, id) => {
      const col = id ? [0.12, 0.36, 0.95] : [0.95, 0.36, 0.05];
      if (on.has('mesh')) for (let t = 0; t < b.surfTris.length; t += 3) for (const [p, q] of [[0, 1], [1, 2], [2, 0]]) {
        const i = b.surfTris[t + p], j = b.surfTris[t + q]; if (i < j) this.seg(x[i * 3], x[i * 3 + 1], x[i * 3 + 2], x[j * 3], x[j * 3 + 1], x[j * 3 + 2], col[0], col[1], col[2]);
      }
      if (on.has('tets')) for (let t = 0; t < b.topo.tetVol.length; t += 1) {
        // 内部構造が見えるよう、手前半分を省いて重心へ縮めて描く
        const q = [0, 1, 2, 3].map((k) => (b.topo.tets[t * 4 + k] + b.offset) * 3), c = [0, 1, 2].map((a) => q.reduce((s, i) => s + x[i + a], 0) / 4);
        const P = q.map((i) => [0, 1, 2].map((a) => c[a] + (x[i + a] - c[a]) * 0.78)), s = 0.45 + 0.55 * ((t * 7) % 10) / 10;
        for (const [m, n] of [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]) this.seg(P[m][0], P[m][1], P[m][2], P[n][0], P[n][1], P[n][2], col[0] * s, col[1] * s, col[2] * s);
      }
      if (on.has('particles')) for (let i = b.offset; i < b.offset + b.count; i++) this.dot(x[i * 3], x[i * 3 + 1], x[i * 3 + 2], 0.012, col[0], col[1], col[2]);
      if (on.has('volume')) for (let t = 0; t < b.topo.tetVol.length; t++) {
        const e = tetVolume(x, b.topo.tets, t, b.offset) / (b.topo.tetVol[t] * b.size ** 3) - 1, k = Math.min(1, Math.abs(e) * 6);
        let cx = 0, cy = 0, cz = 0; for (let q = 0; q < 4; q++) { const i = (b.topo.tets[t * 4 + q] + b.offset) * 3; cx += x[i] / 4; cy += x[i + 1] / 4; cz += x[i + 2] / 4; }
        this.dot(cx, cy, cz, 0.006 + 0.02 * k, e > 0 ? 0.15 + 0.8 * k : 0.15, 0.55 * (1 - k) + 0.1, e < 0 ? 0.25 + 0.7 * k : 0.25);
      }
      if (on.has('velocity')) for (const i of b.surface) { const k = i * 3; this.seg(x[k], x[k + 1], x[k + 2], x[k] + v[k] * 0.09, x[k + 1] + v[k + 1] * 0.09, x[k + 2] + v[k + 2] * 0.09, 0.0, 0.5, 0.42); }
      if (on.has('com')) {
        let cx = 0, cy = 0, cz = 0; for (let i = 0; i < b.count; i++) { const m = b.topo.massFrac[i], k = (b.offset + i) * 3; cx += x[k] * m; cy += x[k + 1] * m; cz += x[k + 2] * m; }
        this.dot(cx, cy, cz, 0.035, 0.05, 0.05, 0.05); this.dot(cx, cy, cz, 0.024, 1, 0.85, 0.1);
        const L = 0.17; this.seg(cx - L, cy, cz, cx + L, cy, cz, 0.05, 0.05, 0.05); this.seg(cx, cy - L, cz, cx, cy + L, cz, 0.05, 0.05, 0.05); this.seg(cx, cy, cz - L, cx, cy, cz + L, 0.05, 0.05, 0.05);
        const T = this.trail[id]; T.push(cx, cy, cz); if (T.length > 540) T.splice(0, 3);
        for (let i = 0; i + 5 < T.length; i += 3) this.seg(T[i], T[i + 1], T[i + 2], T[i + 3], T[i + 4], T[i + 5], col[0], col[1], col[2]);
      }
    });
    if (!on.has('com')) this.trail = [[], []];

    const cloth = w.clothActive && w.cloth;
    if (cloth) {
      if (on.has('particles')) for (let i = 0; i < cloth.count; i++) { const k = (i + w.clothOffset) * 3; this.dot(x[k], x[k + 1], x[k + 2], 0.009, 0.1, 0.45, 0.45); }
      if (on.has('velocity')) for (let i = 0; i < cloth.count; i++) { const k = (i + w.clothOffset) * 3; this.seg(x[k], x[k + 1], x[k + 2], x[k] + v[k] * 0.09, x[k + 1] + v[k + 1] * 0.09, x[k + 2] + v[k + 2] * 0.09, 0, 0.5, 0.42); }
    }
    if (on.has('constraints') || on.has('tension')) {
      for (let e = 0; e < w.edgeL.length; e++) {
        const m = w.edgeMat[e], isCloth = m >= 2 && m <= 4;
        if (isCloth ? !cloth || (!on.has('constraints') && m !== 2) : !on.has('constraints')) continue;
        const i = w.edgeIJ[e * 2] * 3, j = w.edgeIJ[e * 2 + 1] * 3;
        const s = (Math.hypot(x[i] - x[j], x[i + 1] - x[j + 1], x[i + 2] - x[j + 2]) / (w.edgeL0[e] * w.mats[m].scale) - 1) * (isCloth ? 14 : 5);
        heat(s, H); this.seg(x[i], x[i + 1], x[i + 2], x[j], x[j + 1], x[j + 2], H[0], H[1], H[2]);
      }
    }
    if (on.has('contacts') || on.has('normals')) for (const c of probeContacts(w)) {
      const k = KIND[c.kind];
      if (on.has('contacts')) this.dot(c.x, c.y, c.z, 0.017, k[0], k[1], k[2]);
      if (on.has('normals')) this.seg(c.x, c.y, c.z, c.x + c.nx * 0.16, c.y + c.ny * 0.16, c.z + c.nz * 0.16, k[0], k[1], k[2]);
    }
    if (on.has('strain')) this.strain(w);

    const g = this.lines.geometry; g.setDrawRange(0, this.n * 2);
    for (const a of ['position', 'color']) { const q = g.attributes[a] as THREE.BufferAttribute; q.clearUpdateRanges(); q.addUpdateRange(0, Math.max(6, this.n * 6)); q.needsUpdate = true; }
    this.dots.count = this.d; this.dots.visible = this.d > 0; this.lines.visible = this.n > 0;
    this.dots.instanceMatrix.needsUpdate = true; this.dots.instanceColor!.needsUpdate = true;
  }

  /** 節点ごとに、つながる辺の平均ひずみを色にする */
  private strain(w: World): void {
    if (this.topoKey !== w) {
      this.topoKey = w;
      const n = w.bodies[0].count + w.bodies[1].count;
      this.sp = new Float32Array(n * 3); this.sc = new Float32Array(n * 3);
      const g = this.surf.geometry; g.dispose();
      g.setAttribute('position', new THREE.BufferAttribute(this.sp, 3).setUsage(THREE.DynamicDrawUsage));
      g.setAttribute('color', new THREE.BufferAttribute(this.sc, 3).setUsage(THREE.DynamicDrawUsage));
      g.setIndex(new THREE.BufferAttribute(new Uint32Array([...w.bodies[0].surfTris, ...w.bodies[1].surfTris]), 1));
    }
    const { x } = w, n = this.sp.length / 3, s = new Float32Array(n), c = new Float32Array(n);
    for (const b of w.bodies) for (let e = 0; e < b.topo.edgeLen.length; e++) {
      const i = b.topo.edges[e * 2] + b.offset, j = b.topo.edges[e * 2 + 1] + b.offset;
      const q = Math.hypot(x[i * 3] - x[j * 3], x[i * 3 + 1] - x[j * 3 + 1], x[i * 3 + 2] - x[j * 3 + 2]) / (b.topo.edgeLen[e] * b.size) - 1;
      s[i] += Math.abs(q); s[j] += Math.abs(q); c[i]++; c[j]++;
    }
    this.sp.set(x.subarray(0, n * 3));
    for (let i = 0; i < n; i++) { ramp(Math.min(1, (s[i] / c[i]) * 5), H); this.sc.set(H, i * 3); }
    this.surf.geometry.attributes.position.needsUpdate = true; this.surf.geometry.attributes.color.needsUpdate = true;
  }
}

const H = [0, 0, 0];
const KIND = [[0.85, 0.05, 0.75], [0.9, 0.25, 0.0], [0.05, 0.3, 0.95], [0.85, 0.55, 0.0], [0.0, 0.55, 0.75], [0.25, 0.4, 0.4], [0.5, 0.5, 0.5]];
/** 圧縮 = 青、引張 = 赤 */
function heat(s: number, o: number[]): void { const k = Math.min(1, Math.abs(s)); if (s > 0) { o[0] = 0.25 + 0.7 * k; o[1] = 0.45 * (1 - k); o[2] = 0.4 * (1 - k); } else { o[0] = 0.25 * (1 - k); o[1] = 0.45 * (1 - k * 0.6); o[2] = 0.4 + 0.55 * k; } }
function ramp(t: number, o: number[]): void {
  const S = [[0.03, 0.12, 0.3], [0.02, 0.42, 0.5], [0.35, 0.68, 0.25], [0.95, 0.62, 0.06], [0.85, 0.09, 0.05]], f = t * 4, i = Math.min(3, Math.floor(f)), k = f - i;
  for (let c = 0; c < 3; c++) o[c] = S[i][c] + (S[i + 1][c] - S[i][c]) * k;
}

/** 表示中の状態に対して接触判定だけをもう一度行い、結果の座標は元に戻す */
export function probeContacts(w: World): ContactPoint[] {
  const x = w.x.slice(), fy = w.frames.map((f) => f.pos[1]);
  w.p.set(w.x); for (const f of w.frames) { f.ppos = [...f.pos]; f.pquat = [...f.quat]; }
  const rec: ContactPoint[] = [], hits = w.contacts.hits.slice();
  w.contacts.record = rec; w.contacts.broadphase(); w.contacts.solve(); w.contacts.record = null;
  w.contacts.hits.set(hits); w.contacts.push.fill(0);
  w.x.set(x); w.frames.forEach((f, i) => (f.pos[1] = fy[i]));
  return rec;
}
