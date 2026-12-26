import * as THREE from 'three/webgpu';
import type { Engine } from './engine/types';
import { GRAB_MAX, GRAB_SLOTS, POKE_SLOTS } from './physics/world';
import type { Orbit } from './render/orbit';
import type { Stage } from './render/stage';

/**
 * 入力の割り当て。
 * 物に触れたポインターは「つかむ / 押す」、それ以外は視点操作に決め、途中で役割を変えない。
 * 例外はタッチで 2 本目の指が背景に触れたときだけで、つかみを離して視点操作へ切り替える。
 */
interface Drag { slots: number[]; plane: THREE.Plane; start: THREE.Vector3; origins: THREE.Vector3[]; x: number; y: number; t: number; moved: boolean; hit: THREE.Vector3; normal: THREE.Vector3; body: number }
type Role = 'grab' | 'orbit' | 'pan' | 'camera2';

export interface InputHost { engine(): Engine; stage(): Stage; both(): boolean; onInteract(): void }

export class Input {
  private ray = new THREE.Raycaster();
  private drags = new Map<number, Drag>();
  private roles = new Map<number, Role>();
  private pts = new Map<number, { x: number; y: number }>();
  private used = new Set<number>();
  private pokeNext = 0;
  private hoverT = 0;

  constructor(private el: HTMLCanvasElement, private orbit: Orbit, private host: InputHost) {
    el.addEventListener('pointerdown', this.down);
    el.addEventListener('pointermove', this.move);
    for (const e of ['pointerup', 'pointercancel', 'lostpointercapture'] as const) el.addEventListener(e, this.up);
    el.addEventListener('wheel', (e) => { e.preventDefault(); orbit.zoom(Math.exp(Math.max(-60, Math.min(60, e.deltaY)) * 0.0025)); }, { passive: false });
    el.addEventListener('contextmenu', (e) => e.preventDefault());
    window.addEventListener('blur', () => this.cancelAll());
  }

  private cast(cx: number, cy: number): { p: THREE.Vector3; n: THREE.Vector3; body: number } | null {
    const r = this.el.getBoundingClientRect(), st = this.host.stage();
    this.ray.setFromCamera(new THREE.Vector2(((cx - r.left) / r.width) * 2 - 1, -((cy - r.top) / r.height) * 2 + 1), st.camera);
    this.ray.layers.enableAll();
    const w = this.host.engine().world;
    const list: [THREE.Mesh, number][] = st.jellies.map((j, i) => [j.mesh, i]);
    if (w.clothActive && st.cloth.mesh) list.push([st.cloth.mesh, 2]);
    let best: { p: THREE.Vector3; n: THREE.Vector3; body: number; d: number } | null = null;
    for (const [m, body] of list) {
      m.geometry.computeBoundingSphere();
      const h = this.ray.intersectObject(m, false)[0];
      if (h && (!best || h.distance < best.d)) best = { p: h.point, n: h.face!.normal.clone(), body, d: h.distance };
    }
    // ネットは細いので、視線に近い粒子を拾う
    if (w.clothActive && w.cloth?.spec.kind === 'net') {
      const q = new THREE.Vector3();
      for (let i = 0; i < w.cloth.count; i++) {
        const k = (i + w.clothOffset) * 3; q.set(w.x[k], w.x[k + 1], w.x[k + 2]);
        const d = q.distanceTo(this.ray.ray.origin);
        if (this.ray.ray.distanceToPoint(q) < 0.045 && (!best || d < best.d)) best = { p: q.clone(), n: this.ray.ray.direction.clone().negate(), body: 2, d };
      }
    }
    if (best && best.n.dot(this.ray.ray.direction) > 0) best.n.negate();
    return best;
  }

  /** つかんだ点の近くの粒子を、近い順に集める */
  private pick(body: number, p: THREE.Vector3): number[] {
    const w = this.host.engine().world;
    const from = body < 2 ? w.bodies[body].offset : w.clothOffset, n = body < 2 ? w.bodies[body].count : w.cloth!.count;
    const R = body < 2 ? 0.3 : 0.17, c: [number, number][] = [];
    for (let i = from; i < from + n; i++) { const d = Math.hypot(w.x[i * 3] - p.x, w.x[i * 3 + 1] - p.y, w.x[i * 3 + 2] - p.z); if (d < R) c.push([d, i]); }
    return c.sort((a, b) => a[0] - b[0]).slice(0, GRAB_MAX).map((q) => q[1]);
  }

  private slot(): number { for (let i = 0; i < GRAB_SLOTS; i++) if (!this.used.has(i)) { this.used.add(i); return i; } return -1; }

  /** もう片方のゼリーで同じ位置にあたる点 */
  private twin(body: number, p: THREE.Vector3): THREE.Vector3 {
    const w = this.host.engine().world, c = [0, 1].map((b) => { const q = w.bodies[b], v = new THREE.Vector3(); for (let i = 0; i < q.count; i++) { const m = q.topo.massFrac[i], k = (q.offset + i) * 3; v.x += w.x[k] * m; v.y += w.x[k + 1] * m; v.z += w.x[k + 2] * m; } return v; });
    return p.clone().sub(c[body]).add(c[1 - body]);
  }

  private startGrab(id: number, e: PointerEvent, h: { p: THREE.Vector3; n: THREE.Vector3; body: number }): boolean {
    const s = this.slot(); if (s < 0) return false;
    const eng = this.host.engine(), slots = [s], origins = [h.p.clone()];
    const grab = (slot: number, body: number, p: THREE.Vector3) => { const parts = this.pick(body, p); if (parts.length) eng.apply({ type: 'grab', slot, particles: parts, x: p.x, y: p.y, z: p.z }); };
    grab(s, h.body, h.p);
    if (this.host.both() && h.body < 2) { const t = this.slot(); if (t >= 0) { const q = this.twin(h.body, h.p); slots.push(t); origins.push(q); grab(t, 1 - h.body, q); } }
    const dir = this.host.stage().camera.getWorldDirection(new THREE.Vector3());
    this.drags.set(id, { slots, origins, plane: new THREE.Plane().setFromNormalAndCoplanarPoint(dir, h.p), start: h.p.clone(), x: e.clientX, y: e.clientY, t: performance.now(), moved: false, hit: h.p, normal: h.n, body: h.body });
    return true;
  }

  private down = (e: PointerEvent): void => {
    e.preventDefault(); this.host.onInteract();
    try { this.el.setPointerCapture(e.pointerId); } catch { /* 合成イベントでは失敗してよい */ }
    this.pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (e.pointerType === 'mouse') {
      if (e.button === 2) { this.roles.set(e.pointerId, 'orbit'); return; }
      if (e.shiftKey || e.button === 1) { this.roles.set(e.pointerId, 'pan'); return; }
    }
    const h = this.cast(e.clientX, e.clientY);
    if (h && ![...this.roles.values()].includes('camera2')) {
      if (this.startGrab(e.pointerId, e, h)) { this.roles.set(e.pointerId, 'grab'); this.el.style.cursor = 'grabbing'; return; }
    }
    if (e.pointerType !== 'mouse' && this.pts.size >= 2) {
      // 2 本指: つかんでいた指も含めて視点操作へ移る
      for (const id of this.pts.keys()) { this.endGrab(id, false); this.roles.set(id, 'camera2'); }
      return;
    }
    this.roles.set(e.pointerId, 'orbit');
  };

  private move = (e: PointerEvent): void => {
    const last = this.pts.get(e.pointerId);
    if (!last) { if (e.pointerType === 'mouse') this.hover(e); return; }
    const dx = e.clientX - last.x, dy = e.clientY - last.y, role = this.roles.get(e.pointerId);
    if (role === 'camera2') {
      const two = [...this.pts.entries()].slice(0, 2), other = two.find(([id]) => id !== e.pointerId)?.[1];
      if (other && two.some(([id]) => id === e.pointerId)) {
        const a = Math.hypot(last.x - other.x, last.y - other.y), b = Math.hypot(e.clientX - other.x, e.clientY - other.y);
        if (a > 1 && b > 1) this.orbit.zoom(a / b);
        // 2 本が同じ向きへ動いたぶんだけ回転する
        this.orbit.rotate(dx * 0.5, dy * 0.5);
      }
    } else if (role === 'orbit') this.orbit.rotate(dx, dy);
    else if (role === 'pan') this.orbit.pan(dx, dy, this.host.stage().camera, this.el.clientHeight);
    else if (role === 'grab') {
      const d = this.drags.get(e.pointerId);
      if (d) {
        if (Math.hypot(e.clientX - d.x, e.clientY - d.y) > 5) d.moved = true;
        const r = this.el.getBoundingClientRect(), p = new THREE.Vector3();
        this.ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), this.host.stage().camera);
        if (d.moved && this.ray.ray.intersectPlane(d.plane, p)) {
          const v = p.sub(d.start).clampLength(0, 3.2);
          d.slots.forEach((s, i) => { const o = d.origins[i]; this.host.engine().apply({ type: 'moveGrab', slot: s, x: o.x + v.x, y: Math.max(0.05, o.y + v.y), z: o.z + v.z }); });
        }
      }
    }
    last.x = e.clientX; last.y = e.clientY;
  };

  private endGrab(id: number, tap: boolean): void {
    const d = this.drags.get(id); if (!d) return;
    this.drags.delete(id);
    const eng = this.host.engine();
    d.slots.forEach((s) => { eng.apply({ type: 'release', slot: s }); this.used.delete(s); });
    // 短く触れて離したら押し込み
    if (tap && !d.moved && performance.now() - d.t < 320) d.origins.forEach((o) => this.poke(o, d.normal));
  }

  private poke(p: THREE.Vector3, n: THREE.Vector3): void {
    const view = this.host.stage().camera.getWorldDirection(new THREE.Vector3());
    const dir = n.clone().negate().multiplyScalar(0.7).addScaledVector(view, 0.5).normalize();
    this.host.engine().apply({ type: 'poke', slot: this.pokeNext, x: p.x, y: p.y, z: p.z, dx: dir.x, dy: dir.y, dz: dir.z });
    this.pokeNext = (this.pokeNext + 1) % POKE_SLOTS;
  }

  private up = (e: PointerEvent): void => {
    if (!this.pts.has(e.pointerId)) return;
    if (this.roles.get(e.pointerId) === 'grab') this.endGrab(e.pointerId, e.type === 'pointerup');
    this.pts.delete(e.pointerId); this.roles.delete(e.pointerId);
    this.el.style.cursor = '';
  };

  private hover(e: PointerEvent): void {
    const t = performance.now(); if (t - this.hoverT < 90 || e.buttons) return;
    this.hoverT = t; this.el.style.cursor = this.cast(e.clientX, e.clientY) ? 'grab' : '';
  }

  /** 実験を組み直すときは、古い粒子番号を持つつかみをすべて破棄する */
  cancelAll(): void { for (const id of [...this.drags.keys()]) this.endGrab(id, false); this.used.clear(); for (const id of this.roles.keys()) if (this.roles.get(id) === 'grab') this.roles.set(id, 'orbit'); }
}
