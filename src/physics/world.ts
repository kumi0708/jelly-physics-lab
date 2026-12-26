import { EXPERIMENTS } from '../experiments';
import type { Experiment } from '../experiments/types';
import { buildCloth, MAT_BEND, MAT_ROPE, MAT_SHEAR, MAT_STRETCH, type ClothSpec, type ClothTopology } from './cloth';
import { ContactSolver, surfaceNeighbors } from './contacts';
import { buildJellyTopology, SKIN, type JellyTopology } from './jellyMesh';
import { greedyColor, quatAxis, rotate, smooth, type Quat, type Vec3 } from './math';
import * as S from './solver';
import { HALF_GAP, SHEET } from './presets';
import {
  GROUP_CLOTH, GROUP_PLATE, GROUP_ROPE,
  type BodyId, type Command, type CommonParams, type JellyParams, type WorldConfig,
} from './types';

/** 1G に対応するシーン単位の重力加速度 (1 単位 ≒ 8 cm、見やすさのため実寸より遅くしている) */
export const G_UNIT = 14;
export const BOUNDS: Vec3 = [3.7, 6, 2.15];
/** 近傍探索と剛体減衰の間隔 (サブステップ) */
export const BROAD_EVERY = 4;
export const GRAB_SLOTS = 4;
export const GRAB_MAX = 40;
export const POKE_SLOTS = 4;

export type FrameKind = 'box' | 'cyl' | 'capsule' | 'sphere' | 'anchor';

/** 衝突形状と取り付け点を兼ねる剛体フレーム */
export interface Frame {
  id: string;
  kind: FrameKind;
  /** box: 半寸 / cyl: [半径, 半高] / capsule: [半長(x軸)] */
  half: Vec3;
  /** 角丸、カプセルや球の半径 */
  round: number;
  pos: Vec3;
  quat: Quat;
  ppos: Vec3;
  pquat: Quat;
  friction: number;
  restitution: number;
  collide: boolean;
  /** 衝突対象のグループビット */
  mask: number;
  attachOn: boolean;
  /** 力制御プレート: y 方向だけ動く粒子として解く */
  dyn: number;
  mass: number;
  acc: number;
  drag: number;
  yMin: number;
  yMax: number;
  visual: string;
}

export interface MaterialRow {
  alpha: number;
  tau: number;
  scale: number;
  plasticRate: number;
  yield: number;
}

interface RopeSpec { body: BodyId; frame: number; from: Vec3; to: Vec3; segs: number }
type NodeSet = 'topCap' | 'bottomCap' | 'all';
interface AttachSpec { body: BodyId; nodes: NodeSet; frame: number; k: number }

export interface JellyBody {
  topo: JellyTopology;
  offset: number;
  count: number;
  spawn: Vec3;
  velocity: Vec3;
  surface: Int32Array;
  surfTris: Uint32Array;
  /** 表面節点ごとの近傍 K 個 (先頭は自分)。節点番号で引く */
  surfNbr: Int32Array;
  /** 塑性変形で書き換わるクラスタ静止形状 */
  clusters: S.Cluster[];
  smAlpha: number;
  bulkInv: number;
  size: number;
  rigidDamp: number;
}

export class World {
  exp: Experiment;
  cfg: WorldConfig;
  h: number;
  t = 0;
  sub = 0;

  n = 0;
  x!: Float32Array;
  v!: Float32Array;
  p!: Float32Array;
  w!: Float32Array;
  group!: Uint8Array;
  normals!: Float32Array;
  goal!: Float32Array;
  goalW!: Float32Array;

  bodies: JellyBody[] = [];
  jelly: [JellyParams, JellyParams];

  /** 0,1: ゼリー / 2–4: 布 / 5: ひも */
  mats: MaterialRow[] = [];
  edgeIJ!: Uint32Array;
  edgeL!: Float32Array;
  edgeL0!: Float32Array;
  edgeMat!: Uint8Array;
  /** α に掛ける係数。ゼリーは k = E·L なので 1/L */
  edgeScale!: Float32Array;
  /** 色の境界 [ゼリー+ひも][布] */
  edgeColors: number[] = [];
  clothEdgeColors: number[] = [];
  tetIdx!: Uint32Array;
  tetV0!: Float32Array;
  tetBody!: Uint8Array;
  tetColors: number[] = [];

  cloth: ClothTopology | null = null;
  clothOffset = 0;
  clothActive = false;
  clothLift = -1;
  clothPinned = true;
  ropes: { start: number; count: number; body: BodyId }[] = [];
  ropeOffset = 0;

  frames: Frame[] = [];
  attP!: Int32Array;
  attF!: Int32Array;
  attL!: Float32Array;
  attK!: Float32Array;
  attCount = 0;
  grabBase = 0;
  /** 命令でトポロジー以外のデータが変わったことを GPU へ知らせる版番号 */
  rev = { attach: 0, mats: 0, particles: 0, cloth: 0 };

  contacts: ContactSolver;
  recoveries = 0;
  /** 重心の衝突則: [A–固体, B–固体, A–B] */
  bounce: S.Bounce[] = [0, 1, 2].map(() => ({ on: true, vin: 0, t: 0, n: [0, 1, 0] }));
  lastU: number[][] = [[0, 0, 0], [0, 0, 0]];
  /** 実験モジュールが自由に使える状態 */
  state: Record<string, number> = {};

  private clothSpec: ClothSpec | null = null;
  private ropeSpecs: RopeSpec[] = [];
  private attachSpecs: AttachSpec[] = [];
  private grabFrame = 0;
  private pokeFrame = 0;
  private handFrame = 0;
  private grabTarget: Vec3[] = [];
  private pokes: { t: number; o: Vec3; d: Vec3 }[] = [];

  constructor(cfg: WorldConfig) {
    this.cfg = structuredClone(cfg);
    this.jelly = this.cfg.jelly;
    this.exp = EXPERIMENTS[cfg.mode];
    this.h = 1 / 60 / (cfg.common.substeps || cfg.mesh.substeps);
    this.contacts = new ContactSolver(this);
    this.setup();
  }

  param(key: string): number {
    return this.cfg.exp[key] ?? this.exp.params.find((p) => p.key === key)?.default ?? 0;
  }
  get common(): CommonParams { return this.cfg.common; }

  // ---- 実験モジュール向けの組み立て API ----

  addFrame(f: Partial<Frame> & { id: string; kind: FrameKind; pos: Vec3 }): number {
    const quat = f.quat ?? ([0, 0, 0, 1] as Quat);
    this.frames.push({
      half: [0, 0, 0], round: 0, friction: 1, restitution: 1, collide: f.kind !== 'anchor', mask: 15,
      attachOn: true, dyn: -1, mass: 0, acc: 0, drag: 0, yMin: -10, yMax: 10, visual: 'none',
      ...f, quat: [...quat] as Quat, ppos: [...f.pos] as Vec3, pquat: [...quat] as Quat,
    });
    return this.frames.length - 1;
  }
  frame(id: string): Frame { return this.frames.find((f) => f.id === id)!; }
  addTable(): void {
    this.addFrame({ id: 'table', kind: 'box', pos: [0, -1, 0], half: [5, 1, 3], visual: 'none' });
  }
  /** 左右の置き位置の x。大きいサイズを選んだときは、最初から重ならないよう間を広げる */
  sideX(b: number, half = HALF_GAP): number {
    const x = Math.max(half, 0.3 * (this.jelly[0].size + this.jelly[1].size) + 0.05);
    return b ? x : -x;
  }
  /** 2 個を同時に覆う布 */
  setSheet(y: number, active: boolean): void { this.setCloth({ kind: 'sheet', ...SHEET, spacing: this.cfg.mesh.clothSpacing, holeSize: 0, center: [0, y, 0], framed: false }, active); }
  placeJelly(b: BodyId, pos: Vec3, vel: Vec3 = [0, 0, 0]): void {
    this.bodies[b].spawn = pos; this.bodies[b].velocity = vel;
  }
  setCloth(spec: ClothSpec, active: boolean): void { this.clothSpec = spec; this.clothActive = active; }
  addRope(r: RopeSpec): void { this.ropeSpecs.push(r); }
  attachNodes(a: AttachSpec): void { this.attachSpecs.push(a); }

  // ---- 初期化 ----

  private setup(): void {
    const { mesh } = this.cfg;
    for (const b of [0, 1] as BodyId[]) {
      const topo = buildJellyTopology(this.jelly[b].shape, mesh.rings, mesh.layers);
      this.bodies.push({
        topo, offset: 0, count: topo.nodeCount, spawn: [this.sideX(b), 0, 0], velocity: [0, 0, 0],
        surface: new Int32Array(0), surfTris: new Uint32Array(0), surfNbr: new Int32Array(0), clusters: [], smAlpha: 0, bulkInv: 0, size: this.jelly[b].size, rigidDamp: 0,
      });
    }
    this.exp.build(this);

    this.grabFrame = this.frames.length;
    for (let i = 0; i < GRAB_SLOTS; i++) {
      this.addFrame({ id: `grab${i}`, kind: 'anchor', pos: [0, 0, 0], attachOn: false });
      this.grabTarget.push([0, 0, 0]);
    }
    this.pokeFrame = this.frames.length;
    for (let i = 0; i < POKE_SLOTS; i++) {
      this.addFrame({ id: `poke${i}`, kind: 'sphere', pos: [0, -20, 0], round: 0.13, mask: 7, collide: false, friction: 0.3, restitution: 0, visual: 'finger' });
      this.pokes.push({ t: -1, o: [0, 0, 0], d: [0, -1, 0] });
    }
    this.handFrame = this.frames.length;
    this.addFrame({ id: 'hand0', kind: 'anchor', pos: [0, 0, 0], attachOn: false });
    this.addFrame({ id: 'hand1', kind: 'anchor', pos: [0, 0, 0], attachOn: false });

    if (this.clothSpec) this.cloth = buildCloth(this.clothSpec);

    // 粒子の割り当て: [A][B][布][ひも][プレート]
    let n = 0;
    for (const b of this.bodies) { b.offset = n; n += b.count; }
    this.clothOffset = n; n += this.cloth?.count ?? 0;
    this.ropeOffset = n;
    for (const r of this.ropeSpecs) { this.ropes.push({ start: n, count: r.segs + 1, body: r.body }); n += r.segs + 1; }
    for (const f of this.frames) if (f.dyn === -2) f.dyn = n++;
    this.n = n;
    this.x = new Float32Array(n * 3); this.v = new Float32Array(n * 3); this.p = new Float32Array(n * 3);
    this.w = new Float32Array(n); this.group = new Uint8Array(n);
    this.normals = new Float32Array(n * 3); this.goal = new Float32Array(n * 3); this.goalW = new Float32Array(n);

    this.bodies.forEach((b, id) => {
      b.surface = Int32Array.from(b.topo.surface, (i) => i + b.offset);
      b.surfTris = b.topo.surfTris.map((i) => i + b.offset);
      b.surfNbr = surfaceNeighbors(b.topo, b.offset);
      b.clusters = S.makeClusters(b.topo, b.offset);
      this.group.fill(id, b.offset, b.offset + b.count);
      this.spawnJelly(id as BodyId);
    });
    if (this.cloth) {
      this.group.fill(GROUP_CLOTH, this.clothOffset, this.clothOffset + this.cloth.count);
      this.resetCloth();
    }
    this.buildConstraints();
    for (const f of this.frames) if (f.dyn >= 0) {
      this.group[f.dyn] = GROUP_PLATE; this.w[f.dyn] = 1 / f.mass; this.x.set(f.pos, f.dyn * 3);
    }
    this.buildAttachments();
    this.applyJelly(0); this.applyJelly(1); this.applyCommon();
    this.p.set(this.x);
    S.updateNormals(this);
  }

  private spawnJelly(id: BodyId): void {
    const b = this.bodies[id], s = this.jelly[id].size;
    for (let i = 0; i < b.count; i++) {
      const k = (b.offset + i) * 3;
      for (let c = 0; c < 3; c++) {
        this.x[k + c] = b.topo.rest[i * 3 + c] * s + b.spawn[c];
        this.v[k + c] = b.velocity[c];
      }
      // 小さいゼリーでは表面余白だけ浮くので底面を接地高さに合わせる
      this.x[k + 1] += SKIN * (1 - s);
    }
  }

  private buildConstraints(): void {
    const ij: number[] = [], L: number[] = [], mat: number[] = [], sc: number[] = [];
    this.bodies.forEach((b, id) => {
      for (let e = 0; e < b.topo.edgeLen.length; e++) {
        ij.push(b.topo.edges[e * 2] + b.offset, b.topo.edges[e * 2 + 1] + b.offset);
        L.push(b.topo.edgeLen[e]); mat.push(id); sc.push(1 / b.topo.edgeLen[e]);
      }
    });
    this.ropeSpecs.forEach((r, ri) => {
      const { start } = this.ropes[ri];
      const b = this.bodies[r.body];
      for (let k = 0; k <= r.segs; k++) {
        const f = k / r.segs;
        for (let c = 0; c < 3; c++) this.x[(start + k) * 3 + c] = r.from[c] + (r.to[c] - r.from[c]) * f;
        this.group[start + k] = GROUP_ROPE; this.w[start + k] = 1 / 0.012;
        if (k > 0) { ij.push(start + k - 1, start + k); L.push(Math.hypot(r.to[0] - r.from[0], r.to[1] - r.from[1], r.to[2] - r.from[2]) / r.segs); mat.push(MAT_ROPE); sc.push(1); }
      }
      const last = (start + r.segs) * 3;
      for (const i of b.topo.topCap) {
        const k = (b.offset + i) * 3;
        ij.push(start + r.segs, b.offset + i); mat.push(MAT_ROPE); sc.push(1);
        L.push(Math.hypot(this.x[last] - this.x[k], this.x[last + 1] - this.x[k + 1], this.x[last + 2] - this.x[k + 2]));
      }
    });
    const nMain = L.length;
    const main = greedyColor(new Uint32Array(ij), 2, this.n);
    this.edgeColors = main.offsets;
    let order = Array.from(main.order);
    if (this.cloth) {
      const c = this.cloth, off = this.clothOffset;
      for (let e = 0; e < c.edgeLen.length; e++) { ij.push(c.edges[e * 2] + off, c.edges[e * 2 + 1] + off); L.push(c.edgeLen[e]); mat.push(c.edgeMat[e]); sc.push(1); }
      const cl = greedyColor(c.edges, 2, c.count);
      this.clothEdgeColors = cl.offsets.map((o) => o + nMain);
      order = order.concat(Array.from(cl.order, (e) => e + nMain));
    }
    const m = L.length;
    this.edgeIJ = new Uint32Array(m * 2); this.edgeL = new Float32Array(m); this.edgeMat = new Uint8Array(m); this.edgeScale = new Float32Array(m);
    order.forEach((e, k) => {
      this.edgeIJ[k * 2] = ij[e * 2]; this.edgeIJ[k * 2 + 1] = ij[e * 2 + 1];
      this.edgeL[k] = L[e]; this.edgeMat[k] = mat[e]; this.edgeScale[k] = sc[e];
    });
    this.edgeL0 = this.edgeL.slice();

    const tet: number[] = [], vol: number[] = [], tb: number[] = [];
    this.bodies.forEach((b, id) => {
      for (let t = 0; t < b.topo.tetVol.length; t++) {
        for (let k = 0; k < 4; k++) tet.push(b.topo.tets[t * 4 + k] + b.offset);
        vol.push(b.topo.tetVol[t]); tb.push(id);
      }
    });
    const tc = greedyColor(new Uint32Array(tet), 4, this.n);
    this.tetColors = tc.offsets;
    const nt = vol.length;
    this.tetIdx = new Uint32Array(nt * 4); this.tetV0 = new Float32Array(nt); this.tetBody = new Uint8Array(nt);
    tc.order.forEach((t, k) => {
      for (let q = 0; q < 4; q++) this.tetIdx[k * 4 + q] = tet[t * 4 + q];
      this.tetV0[k] = vol[t]; this.tetBody[k] = tb[t];
    });
  }

  private buildAttachments(): void {
    const P: number[] = [], F: number[] = [], L: number[] = [], K: number[] = [];
    const add = (i: number, frame: number, k: number) => {
      const f = this.frames[frame];
      P.push(i); F.push(frame); K.push(k);
      for (let c = 0; c < 3; c++) L.push(this.x[i * 3 + c] - f.pos[c]);
    };
    for (const a of this.attachSpecs) {
      const b = this.bodies[a.body];
      const nodes = a.nodes === 'all' ? Array.from({ length: b.count }, (_, i) => i) : b.topo[a.nodes];
      for (const i of nodes) add(i + b.offset, a.frame, a.k);
    }
    this.ropeSpecs.forEach((r, i) => add(this.ropes[i].start, r.frame, 1e6));
    if (this.cloth?.spec.framed) {
      const id = this.frames.findIndex((f) => f.id === 'clothFrame');
      for (const i of this.cloth.border) add(i + this.clothOffset, id, 1e5);
    }
    this.cloth?.corners.forEach((c, k) => c.forEach((i) => add(i + this.clothOffset, this.handFrame + k, 400)));
    this.grabBase = P.length;
    for (let s = 0; s < GRAB_SLOTS; s++) for (let i = 0; i < GRAB_MAX; i++) { P.push(-1); F.push(this.grabFrame + s); K.push(0); L.push(0, 0, 0); }
    this.attP = new Int32Array(P); this.attF = new Int32Array(F); this.attL = new Float32Array(L); this.attK = new Float32Array(K);
    this.attCount = P.length;
  }

  /** 現在のゼリーより少し上に布を平らに置く */
  resetCloth(): void {
    const c = this.cloth;
    if (!c) return;
    let top = c.spec.center[1];
    if (!c.spec.framed) {
      top = 0.4;
      for (const b of this.bodies) for (const i of b.surface) top = Math.max(top, this.x[i * 3 + 1]);
      top += 0.22;
    }
    const o = this.clothOffset * 3;
    for (let i = 0; i < c.count; i++) {
      this.x[o + i * 3] = c.rest[i * 3];
      this.x[o + i * 3 + 1] = c.rest[i * 3 + 1] - c.spec.center[1] + top;
      this.x[o + i * 3 + 2] = c.rest[i * 3 + 2];
    }
    this.v.fill(0, o, o + c.count * 3);
    this.p.set(this.x.subarray(o, o + c.count * 3), o);
    this.clothLift = -1;
    this.rev.cloth++;
  }

  // ---- パラメータ → 物理定数 ----

  private applyJelly(id: BodyId): void {
    const p = this.jelly[id], b = this.bodies[id];
    const S01 = p.hardness / 100, el = p.elasticity / 100;
    const E = 3.4 * Math.pow(10, S01 * 2.35);
    b.size = p.size;
    for (let i = 0; i < b.count; i++) this.w[b.offset + i] = 1 / (b.topo.massFrac[i] * p.mass);
    this.mats[id] = {
      alpha: 1 / E,
      tau: 0.0004 + 0.05 * Math.pow(p.viscosity / 100, 2.2),
      scale: p.size,
      plasticRate: 7 * Math.pow(p.plasticity / 100, 1.5),
      yield: 0.16 * (1 - p.plasticity / 100) + 0.012,
    };
    b.smAlpha = 1 / (E * b.topo.spacing * (0.015 + 0.9 * Math.pow(el, 1.6)));
    b.bulkInv = 1 / (E * 14 + 260);
    b.rigidDamp = 14 * Math.pow(p.damping / 100, 1.8);
    this.rev.mats++;
  }

  private applyCommon(): void {
    const c = this.cfg.common;
    // 布の質量はゼリー 1 個の約 4 割 を基準にする
    if (this.cloth) {
      // 枠に張る素材はゼリー 2 個分の荷重を受けるため、収束しやすい重さにする
      const m = ((this.cloth.spec.framed ? 0.9 : 0.4) * c.clothWeight) / this.cloth.count;
      this.w.fill(1 / m, this.clothOffset, this.clothOffset + this.cloth.count);
    }
    const st = c.clothStiffness / 100, sx = c.clothStretch / 100;
    const kStretch = (this.cloth?.spec.framed ? 16000 : 2600) * Math.pow(10, -2.2 * sx);
    const base = { scale: 1, plasticRate: 0, yield: 1 };
    this.mats[MAT_STRETCH] = { ...base, alpha: 1 / kStretch, tau: 0.002 };
    this.mats[MAT_SHEAR] = { ...base, alpha: 1 / (kStretch * (0.0005 + 0.3 * st * st * st)), tau: 0.002 };
    this.mats[MAT_BEND] = { ...base, alpha: 1 / (0.004 * Math.pow(10, st * 4.6)), tau: 0.004 };
    this.mats[MAT_ROPE] = { ...base, alpha: 1 / 9000, tau: 0.002 };
    this.h = 1 / 60 / (c.substeps || this.cfg.mesh.substeps);
    this.rev.mats++;
  }

  // ---- 命令 ----

  apply(cmd: Command): void {
    switch (cmd.type) {
      case 'jelly': this.jelly[cmd.body] = structuredClone(cmd.params); this.applyJelly(cmd.body); break;
      case 'common': this.cfg.common = { ...cmd.params }; this.applyCommon(); break;
      case 'exp': this.cfg.exp = { ...cmd.params }; break;
      case 'action': if (cmd.name === 'shake') this.shake(); else this.exp.action?.(this, cmd.name); break;
      case 'grab': {
        const f = this.frames[this.grabFrame + cmd.slot];
        f.pos = [cmd.x, cmd.y, cmd.z]; f.ppos = [...f.pos]; f.attachOn = true;
        this.grabTarget[cmd.slot] = [cmd.x, cmd.y, cmd.z];
        const base = this.grabBase + cmd.slot * GRAB_MAX;
        const m = Math.min(GRAB_MAX, cmd.particles.length);
        for (let k = 0; k < GRAB_MAX; k++) {
          const i = k < m ? cmd.particles[k] : -1;
          this.attP[base + k] = i;
          if (i < 0) continue;
          for (let c = 0; c < 3; c++) this.attL[(base + k) * 3 + c] = this.x[i * 3 + c] - f.pos[c];
          this.attK[base + k] = (this.group[i] === GROUP_CLOTH ? 90 : 420) / m;
        }
        this.rev.attach++;
        break;
      }
      case 'moveGrab': this.grabTarget[cmd.slot] = [cmd.x, cmd.y, cmd.z]; break;
      case 'release': this.frames[this.grabFrame + cmd.slot].attachOn = false; break;
      case 'poke': this.pokes[cmd.slot] = { t: 0, o: [cmd.x, cmd.y, cmd.z], d: [cmd.dx, cmd.dy, cmd.dz] }; break;
      case 'cloth':
        if (!this.cloth) break;
        if (cmd.on) { this.clothActive = true; for (const k of [0, 1]) this.frames[this.handFrame + k].attachOn = false; this.resetCloth(); }
        else if (this.clothActive && this.clothLift < 0) this.liftCloth();
        break;
      case 'unpin': {
        const f = this.frames.find((q) => q.id === 'clothFrame');
        if (f) { f.attachOn = !cmd.on; this.clothPinned = !cmd.on; }
        break;
      }
    }
  }

  /** 左右へ同じ水平速度を与える。上ほど強くして、ゆすったときの揺れを作る */
  private shake(): void {
    this.bodies.forEach((b) => {
      for (let i = 0; i < b.count; i++) {
        const y = b.topo.rest[i * 3 + 1] / b.topo.height;
        this.v[(b.offset + i) * 3] += 3.4 * (0.25 + y);
      }
    });
    this.rev.particles++;
  }

  private liftCloth(): void {
    const cf = this.frames.find((f) => f.id === 'clothFrame');
    if (cf) cf.attachOn = false;
    this.cloth!.corners.forEach((c, k) => {
      const f = this.frames[this.handFrame + k];
      const o = [0, 0, 0];
      for (const i of c) for (let a = 0; a < 3; a++) o[a] += this.x[(i + this.clothOffset) * 3 + a] / c.length;
      f.pos = o as Vec3; f.ppos = [...f.pos]; f.attachOn = true;
    });
    for (let a = 0; a < this.grabBase; a++) if (this.attF[a] >= this.handFrame) {
      const f = this.frames[this.attF[a]];
      for (let c = 0; c < 3; c++) this.attL[a * 3 + c] = this.x[this.attP[a] * 3 + c] - f.pos[c];
    }
    this.clothLift = 0;
    this.rev.attach++;
  }

  // ---- 時間発展 ----

  /** 治具・手・指・布の持ち上げを 1 サブステップ進める。GPU 版もこれを共用する */
  advanceFrames(): void {
    const h = this.h;
    for (const f of this.frames) { f.ppos[0] = f.pos[0]; f.ppos[1] = f.pos[1]; f.ppos[2] = f.pos[2]; f.pquat[0] = f.quat[0]; f.pquat[1] = f.quat[1]; f.pquat[2] = f.quat[2]; f.pquat[3] = f.quat[3]; }
    this.exp.update?.(this, h);
    const follow = 1 - Math.exp(-h * 45);
    for (let s = 0; s < GRAB_SLOTS; s++) {
      const f = this.frames[this.grabFrame + s], g = this.grabTarget[s];
      if (f.attachOn) for (let c = 0; c < 3; c++) f.pos[c] += (g[c] - f.pos[c]) * follow;
    }
    for (let s = 0; s < POKE_SLOTS; s++) {
      const k = this.pokes[s], f = this.frames[this.pokeFrame + s];
      if (k.t < 0) continue;
      k.t += h;
      const depth = 0.34 * (smooth(k.t / 0.11) - smooth((k.t - 0.17) / 0.16)) - 0.16;
      for (let c = 0; c < 3; c++) f.pos[c] = k.o[c] + k.d[c] * depth;
      if (!f.collide) { f.ppos = [...f.pos]; f.collide = true; }
      if (k.t > 0.36) { k.t = -1; f.collide = false; f.pos = [0, -20, 0]; }
    }
    if (this.clothLift >= 0) {
      this.clothLift += h;
      const s = smooth(this.clothLift / 0.5);
      for (const k of [0, 1]) { const f = this.frames[this.handFrame + k]; f.pos[1] += 3.6 * s * h; f.pos[2] -= 0.9 * s * h; }
      if (this.clothLift > 1.7) { this.clothActive = false; this.clothLift = -1; for (const k of [0, 1]) this.frames[this.handFrame + k].attachOn = false; }
    }
  }

  step(n: number): void {
    this.contacts.beginBatch();
    for (let s = 0; s < n; s++) {
      if (this.sub % BROAD_EVERY === 0) { S.updateNormals(this); this.contacts.broadphase(); }
      this.advanceFrames();
      S.integrate(this);
      S.solveAttachments(this);
      S.solveEdges(this, 0, this.edgeColors[this.edgeColors.length - 1]);
      if (this.clothActive) for (let k = 0; k < this.clothIters; k++) S.solveEdges(this, this.clothEdgeColors[0], this.clothEdgeColors[this.clothEdgeColors.length - 1]);
      S.solveTets(this);
      S.solveShapes(this);
      this.contacts.solve();
      S.finish(this);
      this.t += this.h; this.sub++;
      if (this.sub % BROAD_EVERY === 0) S.bodyPass(this, this.h * BROAD_EVERY);
    }
    this.guard();
  }

  /** NaN や発散を検出したら、その物体だけを初期配置へ戻す */
  guard(): boolean {
    let bad = false;
    this.bodies.forEach((b, id) => {
      let sum = 0;
      for (let i = b.offset * 3; i < (b.offset + b.count) * 3; i++) sum += this.x[i] + this.v[i];
      if (Number.isFinite(sum)) return;
      bad = true;
      b.velocity = [0, 0, 0];
      this.spawnJelly(id as BodyId);
      b.clusters = S.makeClusters(b.topo, b.offset);
      for (let e = 0; e < this.edgeL.length; e++) if (this.edgeMat[e] === id) this.edgeL[e] = this.edgeL0[e];
    });
    if (this.cloth && this.clothActive) {
      let sum = 0;
      for (let i = this.clothOffset * 3; i < this.ropeOffset * 3; i++) sum += this.x[i] + this.v[i];
      if (!Number.isFinite(sum)) { bad = true; this.resetCloth(); }
    }
    for (let i = this.ropeOffset * 3; i < this.n * 3; i++) if (!Number.isFinite(this.x[i] + this.v[i])) { this.x[i] = 0; this.v[i] = 0; bad = true; }
    if (bad) { this.recoveries++; this.p.set(this.x); this.rev.particles++; }
    return bad;
  }

  get constraintCount(): number {
    let sm = 0;
    for (const b of this.bodies) for (const c of b.clusters) sm += c.nodes.length;
    const cloth = this.clothActive && this.cloth ? this.cloth.edgeLen.length : 0;
    return this.edgeColors[this.edgeColors.length - 1] + cloth + this.tetV0.length + sm + this.contacts.count;
  }
  /** 枠に張った布は張力が端まで伝わるように反復を増やす */
  get clothIters(): number { return this.cloth?.spec.framed ? 5 : 1; }
  get activeParticles(): number { return this.n - (this.clothActive ? 0 : this.cloth?.count ?? 0); }
}

const _r = [0, 0, 0];
/** フレームのローカル座標をワールドへ */
export function frameToWorld(f: Frame, x: number, y: number, z: number, out: number[], prev = false): void {
  rotate(prev ? f.pquat : f.quat, x, y, z, _r);
  const o = prev ? f.ppos : f.pos;
  out[0] = _r[0] + o[0]; out[1] = _r[1] + o[1]; out[2] = _r[2] + o[2];
}
export { quatAxis };
