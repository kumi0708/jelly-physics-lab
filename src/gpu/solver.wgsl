// XPBD ソフトボディ / 布ソルバー (WebGPU Compute)
// CPU 版 (src/physics/solver.ts, contacts.ts) と同じ拘束を解く。
//  - 距離・体積拘束: グラフ彩色した色ごとに並列 Gauss–Seidel
//  - 接触・Shape Matching: 固定小数点アトミックへ補正を積み、あとでまとめて適用 (Jacobi)

struct Params {
  h: f32, gravity: f32, n: u32, clothOffset: u32,
  ropeOffset: u32, clothActive: u32, nFrames: u32, nTris: u32,
  bounds: vec4f,
  cloth: vec4f,            // 摩擦, 厚み, 自己衝突距離, 織り目の近傍距離²
  mats: array<vec4f, 12>,  // [α, τ, スケール, 塑性速度] [降伏, -, -, -] × 6
  bodies: array<vec4f, 6>, // [SM α, 1/K, サイズ, 剛体減衰] [摩擦, 反発, 質量, 接触半径] [offset, count, 節点間隔, 剛体減衰の間隔] × 2
}
struct Edge { i: u32, j: u32, mat: u32, scale: f32, rest: f32, rest0: f32, pad0: f32, pad1: f32 }
struct Tet { i: vec4u, v0: f32, body: u32, pad0: u32, pad1: u32 }
struct Member { r: vec4f, r0: vec3f, node: u32 }        // r.w = 質量
struct Cluster { start: u32, count: u32, body: u32, weight: f32, q: vec4f }
struct Frame {
  pos: vec4f,   // xyz, 種類 (0 box, 1 cyl, 2 capsule, 3 sphere, 4 anchor)
  quat: vec4f,
  ppos: vec4f,  // xyz, 角丸
  pquat: vec4f,
  half: vec4f,  // xyz, 摩擦
  flag: vec4u,  // 衝突マスク (0 = 無効), 取り付け有効, 動的粒子 + 1, 反発あり
  dyn: vec4f,   // 加速度, 抵抗, y 下限, y 上限
}
struct Attach { i: i32, frame: u32, k: f32, pad: f32, local: vec4f }
struct Bounce { n: vec4f, s: vec4f }                    // s = [接触中, 進入速度, 開始時刻, -]
struct Range { first: u32, count: u32, frameBase: u32, time: f32 }

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> prev: array<vec4f>;   // w = グループ
@group(0) @binding(3) var<storage, read_write> vel: array<vec4f>;
@group(0) @binding(4) var<storage, read> rest: array<vec4f>;         // w = 逆質量
@group(0) @binding(5) var<storage, read_write> nrm: array<vec4f>;    // w = 表面節点なら 1
@group(0) @binding(6) var<storage, read_write> edges: array<Edge>;
@group(0) @binding(7) var<storage, read> tets: array<Tet>;
@group(0) @binding(8) var<storage, read_write> members: array<Member>;
@group(0) @binding(9) var<storage, read_write> clusters: array<Cluster>;
@group(0) @binding(10) var<storage, read_write> acc: array<atomic<i32>>;
@group(0) @binding(11) var<storage, read_write> heads: array<atomic<i32>>;
@group(0) @binding(12) var<storage, read_write> next: array<i32>;
@group(0) @binding(13) var<storage, read> frames: array<Frame>;
@group(0) @binding(14) var<storage, read> attach: array<Attach>;
@group(0) @binding(15) var<storage, read_write> stats: array<atomic<i32>>;
@group(0) @binding(16) var<storage, read> tris: array<u32>;
@group(0) @binding(17) var<storage, read_write> bstate: array<Bounce>; // [A][B][AB][前回の重心速度 A][B]
@group(0) @binding(18) var<storage, read> impulse: array<vec4f>;
@group(1) @binding(0) var<uniform> R: Range;

const FX = 67108864.0;      // 2^26: アトミック加算用の固定小数点
const SKIN = 0.045;
const TABLE = 4096u;
const CELL = 0.3;
const GRIP = 9.0;           // contacts.ts の CLOTH_GRIP と同じ
const JELLY_GRIP = 3.0;     // contacts.ts の JELLY_GRIP と同じ
const PUSH = 8u;            // stats 内の接触法線の開始位置
const G_CLOTH = 2u;
const G_PLATE = 4u;

fn grp(i: u32) -> u32 { return u32(prev[i].w); }
fn inactive(i: u32) -> bool { return P.clothActive == 0u && i >= P.clothOffset && i < P.ropeOffset; }
fn push3(i: u32, d: vec3f) {
  let q = vec3i(round(clamp(d, vec3f(-1.0), vec3f(1.0)) * FX));
  atomicAdd(&acc[i * 4u], q.x); atomicAdd(&acc[i * 4u + 1u], q.y); atomicAdd(&acc[i * 4u + 2u], q.z);
}
fn take3(i: u32) -> vec3f {
  return vec3f(f32(atomicExchange(&acc[i * 4u], 0)), f32(atomicExchange(&acc[i * 4u + 1u], 0)), f32(atomicExchange(&acc[i * 4u + 2u], 0))) / FX;
}
fn rot(q: vec4f, v: vec3f) -> vec3f { let t = 2.0 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
fn rotInv(q: vec4f, v: vec3f) -> vec3f { return rot(vec4f(-q.xyz, q.w), v); }
fn cellOf(p: vec3f, c: f32) -> vec3i { return vec3i(floor(p / c)); }
fn hash(c: vec3i) -> u32 { return u32((c.x * 92837111) ^ (c.y * 689287499) ^ (c.z * 283923481)) & (TABLE - 1u); }

// ---- 予測 ----

@compute @workgroup_size(64) fn integrate(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= P.n || inactive(i)) { return; }
  let gr = grp(i); let x = pos[i].xyz; var v = vel[i].xyz;
  if (gr == G_PLATE) {
    let f = frames[R.frameBase + u32(rest[i].x)];
    v.y = (v.y + f.dyn.x * P.h) * exp(-f.dyn.y * P.h);
    vel[i] = vec4f(0.0, v.y, 0.0, 0.0);
    prev[i] = vec4f(f.ppos.x, x.y, f.ppos.z, prev[i].w);
    pos[i] = vec4f(f.pos.x, clamp(x.y + v.y * P.h, f.dyn.z, f.dyn.w), f.pos.z, 0.0);
    return;
  }
  let a = exp(-select(0.03, 0.9, gr == G_CLOTH) * P.h);
  v = (v + vec3f(0.0, P.gravity * P.h, 0.0)) * a;
  vel[i] = vec4f(v, 0.0); prev[i] = vec4f(x, prev[i].w);
  let b = P.bounds.xyz; var y = x + v * P.h;
  y = vec3f(clamp(y.x, -b.x, b.x), min(y.y, b.y), clamp(y.z, -b.z, b.z));
  pos[i] = vec4f(y, 0.0);
}

@compute @workgroup_size(64) fn addImpulse(@builtin(global_invocation_id) g: vec3u) {
  if (g.x < P.n) { vel[g.x] = vec4f(vel[g.x].xyz + impulse[g.x].xyz, 0.0); }
}

// ---- 固定点・つかみ ----

@compute @workgroup_size(64) fn attachments(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= R.count) { return; }
  let a = attach[g.x]; if (a.i < 0) { return; }
  let f = frames[R.frameBase + a.frame]; if (f.flag.y == 0u) { return; }
  let i = u32(a.i); if (inactive(i)) { return; }
  let ih2 = 1.0 / (P.h * P.h); let w = rest[i].w; let at = ih2 / a.k;
  var fp = f.pos.xyz; let dynamic = f.flag.z > 0u; let pi = f.flag.z - 1u;
  if (dynamic) { fp.y = pos[pi].y; }
  let x = pos[i].xyz;
  var d = rot(f.quat, a.local.xyz) + fp - x;
  let len = length(d); if (len > 0.6) { d *= 0.6 / len; }
  if (dynamic) {
    let wp = rest[pi].w; let s = w / (w + at); let l = d.y / (w + wp + at);
    pos[i] = vec4f(x + vec3f(d.x * s, w * l, d.z * s), 0.0);
    push3(pi, vec3f(0.0, -wp * l, 0.0));
  } else {
    let gam = 0.004 / P.h;
    pos[i] = vec4f(x + (d - gam * (x - prev[i].xyz - f.pos.xyz + f.ppos.xyz)) * (w / ((1.0 + gam) * w + at)), 0.0);
  }
}

/** 粒子に積まれた補正を適用する。プレートは y だけ動く */
@compute @workgroup_size(64) fn applyAcc(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= P.n) { return; }
  let d = take3(i);
  pos[i] = vec4f(pos[i].xyz + d, 0.0);
}

// ---- 距離拘束 (1 色ずつ) ----

@compute @workgroup_size(64) fn distances(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= R.count) { return; }
  let k = R.first + g.x; let e = edges[k];
  let m = P.mats[e.mat * 2u]; let ih2 = 1.0 / (P.h * P.h);
  let xa = pos[e.i].xyz; let xb = pos[e.j].xyz; let wa = rest[e.i].w; let wb = rest[e.j].w;
  let d = xa - xb; let len = length(d); if (len < 1e-7) { return; }
  let n = d / len; let rl = e.rest * m.z; let C = len - rl;
  let rel = dot(n, d - prev[e.i].xyz + prev[e.j].xyz);
  let gm = m.y / P.h; var st = 0.0; if (C > 0.0 && e.mat < 2u) { st = C / rl; }
  let l = -(C + gm * rel) / ((1.0 + gm) * (wa + wb) + m.x * ih2 * e.scale / (1.0 + 9.0 * st * st));
  pos[e.i] = vec4f(xa + n * l * wa, 0.0); pos[e.j] = vec4f(xb - n * l * wb, 0.0);
  if (m.w > 0.0) {
    let over = abs(C) - P.mats[e.mat * 2u + 1u].x * rl;
    if (over > 0.0) { edges[k].rest = clamp(e.rest + sign(C) * over / m.z * m.w * P.h, e.rest0 * 0.45, e.rest0 * 2.2); }
  }
}

// ---- 体積拘束 (1 色ずつ) ----

@compute @workgroup_size(64) fn volumes(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= R.count) { return; }
  let t = tets[R.first + g.x]; let b = P.bodies[t.body * 3u];
  let a = pos[t.i.x].xyz; let p1 = pos[t.i.y].xyz - a; let p2 = pos[t.i.z].xyz - a; let p3 = pos[t.i.w].xyz - a;
  let g1 = cross(p2, p3); let g2 = cross(p3, p1); let g3 = cross(p1, p2); let g0 = -g1 - g2 - g3;
  let V0 = t.v0 * b.z * b.z * b.z; let C6 = dot(g3, p3) - 6.0 * V0;
  let w = vec4f(rest[t.i.x].w, rest[t.i.y].w, rest[t.i.z].w, rest[t.i.w].w);
  let den = dot(w, vec4f(dot(g0, g0), dot(g1, g1), dot(g2, g2), dot(g3, g3))) + 36.0 * V0 * b.y / (P.h * P.h);
  if (den < 1e-20) { return; }
  let l = -C6 / den;
  pos[t.i.x] = vec4f(a + g0 * l * w.x, 0.0);
  pos[t.i.y] = vec4f(pos[t.i.y].xyz + g1 * l * w.y, 0.0);
  pos[t.i.z] = vec4f(pos[t.i.z].xyz + g2 * l * w.z, 0.0);
  pos[t.i.w] = vec4f(pos[t.i.w].xyz + g3 * l * w.w, 0.0);
}

// ---- Shape Matching (1 起動 = 1 クラスタ) ----

fn quatMat(q: vec4f) -> mat3x3f {
  let x = q.x; let y = q.y; let z = q.z; let w = q.w;
  return mat3x3f(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w),
    2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w),
    2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y));
}

@compute @workgroup_size(1) fn shapes(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= R.count) { return; }
  let c = clusters[g.x]; let end = c.start + c.count;
  var cen = vec3f(0.0);
  for (var k = c.start; k < end; k++) { cen += pos[members[k].node].xyz * members[k].r.w; }
  var A = mat3x3f(vec3f(0.0), vec3f(0.0), vec3f(0.0));
  for (var k = c.start; k < end; k++) {
    let m = members[k]; let p = (pos[m.node].xyz - cen) * m.r.w;
    A[0] += p * m.r.x; A[1] += p * m.r.y; A[2] += p * m.r.z;
  }
  var q = c.q;
  for (var it = 0; it < 3; it++) {
    let r = quatMat(q);
    let om = (cross(r[0], A[0]) + cross(r[1], A[1]) + cross(r[2], A[2])) / (abs(dot(r[0], A[0]) + dot(r[1], A[1]) + dot(r[2], A[2])) + 1e-9);
    let an = length(om); if (an < 1e-6) { break; }
    let s = om / an * sin(an * 0.5); let cw = cos(an * 0.5);
    q = normalize(vec4f(cw * q.xyz + s * q.w + cross(s, q.xyz), cw * q.w - dot(s, q.xyz)));
  }
  clusters[g.x].q = q;
  let rm = quatMat(q); let s = P.bodies[c.body * 3u].z;
  let rate = P.mats[c.body * 2u].w * P.h; let yl = P.mats[c.body * 2u + 1u].x * 0.35;
  var dev = 0.0; var size = 0.0;
  for (var k = c.start; k < end; k++) {
    let m = members[k]; let goal = cen + rm * (m.r.xyz * s); let d = goal - pos[m.node].xyz;
    push3(m.node, d * c.weight * 0.0625); atomicAdd(&acc[m.node * 4u + 3u], i32(c.weight * 1024.0));
    dev += dot(abs(d), vec3f(1.0)); size += dot(abs(m.r.xyz * s), vec3f(1.0));
  }
  if (rate > 0.0 && dev > yl * size) {
    let f = min(1.0, rate * (1.0 - yl * size / dev)); let rt = transpose(rm);
    for (var k = c.start; k < end; k++) { let m = members[k]; members[k].r = vec4f(mix(m.r.xyz, rt * ((pos[m.node].xyz - cen) / s), f), m.r.w); }
  }
}

@compute @workgroup_size(64) fn applyShapes(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= P.clothOffset) { return; }
  let d = take3(i) * 16.0; let w = f32(atomicExchange(&acc[i * 4u + 3u], 0)) / 1024.0;
  if (w <= 0.0) { return; }
  let al = P.bodies[grp(i) * 3u].x / (P.h * P.h); let im = rest[i].w;
  pos[i] = vec4f(pos[i].xyz + d / w * (im / (im + al)), 0.0);
}

// ---- 法線と空間ハッシュ ----

@compute @workgroup_size(64) fn triNormals(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= P.nTris) { return; }
  let a = tris[g.x * 3u]; let b = tris[g.x * 3u + 1u]; let c = tris[g.x * 3u + 2u];
  let n = cross(pos[b].xyz - pos[a].xyz, pos[c].xyz - pos[a].xyz);
  push3(a, n); push3(b, n); push3(c, n);
}
@compute @workgroup_size(64) fn finishNormals(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= P.clothOffset) { return; }
  let n = take3(i); let l = length(n);
  if (nrm[i].w > 0.5) { nrm[i] = vec4f(select(vec3f(0.0, 1.0, 0.0), n / max(l, 1e-12), l > 1e-10), 1.0); }
}
@compute @workgroup_size(64) fn clearGrid(@builtin(global_invocation_id) g: vec3u) {
  if (g.x < TABLE * 2u) { atomicStore(&heads[g.x], -1); }
}
/** 前半の表に表面節点、後半の表に布の粒子を連結リストで登録する */
@compute @workgroup_size(64) fn insertGrid(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= P.ropeOffset || inactive(i)) { return; }
  let cloth = i >= P.clothOffset;
  if (!cloth && nrm[i].w < 0.5) { return; }
  let h = select(hash(cellOf(pos[i].xyz, CELL)), TABLE + hash(cellOf(pos[i].xyz, P.cloth.z + 0.03)), cloth);
  next[i] = atomicExchange(&heads[h], i32(i));
}

// ---- 点と表面の接触 (双方向) ----

@compute @workgroup_size(64) fn points(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= P.ropeOffset || inactive(i)) { return; }
  let cloth = i >= P.clothOffset;
  if (!cloth && nrm[i].w < 0.5) { return; }
  let x = pos[i].xyz; let own = grp(i);
  for (var body = 0u; body < 2u; body++) {
    if (body == own) { continue; }
    let rad = P.bodies[body * 3u + 1u].w; let ir2 = 1.0 / (rad * rad);
    let c0 = cellOf(x - rad - 0.03, CELL); let c1 = cellOf(x + rad + 0.03, CELL);
    var sw = 0.0; var pc = vec3f(0.0); var nc = vec3f(0.0); var dp = 0.0; var seen = 0;
    for (var a = c0.x; a <= c1.x; a++) { for (var b = c0.y; b <= c1.y; b++) { for (var c = c0.z; c <= c1.z; c++) {
      var j = atomicLoad(&heads[hash(vec3i(a, b, c))]);
      for (var guard = 0; j >= 0 && guard < 256; guard++) {
        let u = u32(j);
        if (grp(u) == body && all(cellOf(pos[u].xyz, CELL) == vec3i(a, b, c))) {
          let d = x - pos[u].xyz; let t = 1.0 - dot(d, d) * ir2;
          if (t > 0.0) { let w = t * t * t; sw += w; pc += w * pos[u].xyz; nc += w * nrm[u].xyz; dp += w * dot(nrm[u].xyz, d); seen++; }
        }
        j = next[u];
      }
    } } }
    if (sw < 1e-3 || seen < 2) { continue; }
    let nl = length(nc) / sw; if (nl < 0.25) { continue; }
    let n = nc / (sw * nl);
    if (!cloth && dot(nrm[i].xyz, n) > 0.35) { continue; }
    let h = select(SKIN * 1.7, SKIN + P.cloth.y, cloth);
    let C = 0.5 * (dot(n, x - pc / sw) + dp / (sw * nl)) - h;
    if (C >= 0.0) { continue; }
    let Cc = max(C, -0.03); let wi = rest[i].w;
    var ws = wi; var rel = x - prev[i].xyz;
    for (var a = c0.x; a <= c1.x; a++) { for (var b = c0.y; b <= c1.y; b++) { for (var c = c0.z; c <= c1.z; c++) {
      var j = atomicLoad(&heads[hash(vec3i(a, b, c))]);
      for (var guard = 0; j >= 0 && guard < 256; guard++) {
        let u = u32(j);
        if (grp(u) == body && all(cellOf(pos[u].xyz, CELL) == vec3i(a, b, c))) {
          let d = x - pos[u].xyz; let t = 1.0 - dot(d, d) * ir2;
          if (t > 0.0) { let w = t * t * t / sw; ws += w * w * rest[u].w; rel -= w * (pos[u].xyz - prev[u].xyz); }
        }
        j = next[u];
      }
    } } }
    let l = -Cc / ws; let tv = rel - dot(rel, n) * n; let tl = length(tv);
    let muB = P.bodies[body * 3u + 1u].x;
    let mu = select(sqrt(muB * P.bodies[(1u - body) * 3u + 1u].x), GRIP * sqrt(P.cloth.x * muB), cloth);
    var fr = 0.0; if (tl > 1e-9) { fr = -min(1.0, mu * -Cc / tl) / ws; }
    // ゼリーどうしは双方が問い合わせるので半分ずつ受け持つ
    let imp = (n * l + tv * fr) * select(0.5, 1.0, cloth);
    push3(i, imp * wi);
    for (var a = c0.x; a <= c1.x; a++) { for (var b = c0.y; b <= c1.y; b++) { for (var c = c0.z; c <= c1.z; c++) {
      var j = atomicLoad(&heads[hash(vec3i(a, b, c))]);
      for (var guard = 0; j >= 0 && guard < 256; guard++) {
        let u = u32(j);
        if (grp(u) == body && all(cellOf(pos[u].xyz, CELL) == vec3i(a, b, c))) {
          let d = x - pos[u].xyz; let t = 1.0 - dot(d, d) * ir2;
          if (t > 0.0) { push3(u, -imp * (t * t * t / sw * rest[u].w)); }
        }
        j = next[u];
      }
    } } }
    if (cloth) { atomicAdd(&stats[3u + body], 1); }
    else { atomicAdd(&stats[0], 1); touch(2u, n * select(-1.0, 1.0, body == 1u)); }
  }
}
fn touch(slot: u32, n: vec3f) {
  let o = PUSH + slot * 4u; let q = vec3i(n * 1024.0);
  atomicAdd(&stats[o], q.x); atomicAdd(&stats[o + 1u], q.y); atomicAdd(&stats[o + 2u], q.z); atomicAdd(&stats[o + 3u], 1);
}

// ---- 自己衝突 ----

@compute @workgroup_size(64) fn selfPairs(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= P.ropeOffset || inactive(i)) { return; }
  let cloth = i >= P.clothOffset; if (!cloth && nrm[i].w < 0.5) { return; }
  let x = pos[i].xyz; let own = grp(i);
  let D = select(0.08, P.cloth.z, cloth); let cs = select(CELL, P.cloth.z + 0.03, cloth);
  let base = select(0u, TABLE, cloth); let near = select(0.09, P.cloth.w, cloth);
  let c0 = cellOf(x - D - 0.012, cs); let c1 = cellOf(x + D + 0.012, cs);
  var sum = vec3f(0.0); var cnt = 0.0;
  for (var a = c0.x; a <= c1.x; a++) { for (var b = c0.y; b <= c1.y; b++) { for (var c = c0.z; c <= c1.z; c++) {
    var j = atomicLoad(&heads[base + hash(vec3i(a, b, c))]);
    for (var guard = 0; j >= 0 && guard < 128; guard++) {
      let u = u32(j);
      if (u != i && grp(u) == own) {
        let d = x - pos[u].xyz; let l = length(d);
        let q = rest[i].xyz - rest[u].xyz;
        if (l < D && l > 1e-7 && dot(q, q) >= near && all(cellOf(pos[u].xyz, cs) == vec3i(a, b, c))) {
          let n = d / l; let C = l - D; let r = d - prev[i].xyz + prev[u].xyz; let tv = r - dot(r, n) * n; let tl = length(tv);
          var f = 0.0; if (tl > 1e-9) { f = min(1.0, -C * P.cloth.x / tl); }
          sum += (-C * n - tv * f) * (rest[i].w / (rest[i].w + rest[u].w)); cnt += 1.0;
        }
      }
      j = next[u];
    }
  } } }
  if (cnt > 0.0) { push3(i, sum / max(1.0, cnt * 0.5)); atomicAdd(&stats[6], 1); }
}

// ---- 固体 (治具) との接触 ----

fn sdf(f: Frame, fp: vec3f, x: vec3f) -> vec4f {
  let p = rotInv(f.quat, x - fp); let r = f.ppos.w; let kind = u32(f.pos.w);
  var n = vec3f(0.0, 1.0, 0.0); var d = 0.0;
  if (kind == 0u) {
    let q = abs(p) - f.half.xyz + r; let m = max(q, vec3f(0.0)); let l = length(m); let sg = select(vec3f(-1.0), vec3f(1.0), p >= vec3f(0.0));
    if (l > 1e-7) { n = m / l * sg; d = l - r; }
    else if (q.y >= q.x && q.y >= q.z) { n = vec3f(0.0, sg.y, 0.0); d = q.y - r; }
    else if (q.x >= q.z) { n = vec3f(sg.x, 0.0, 0.0); d = q.x - r; }
    else { n = vec3f(0.0, 0.0, sg.z); d = q.z - r; }
  } else if (kind == 1u) {
    let rr = length(p.xz); let q = vec2f(rr - f.half.x, abs(p.y) - f.half.y) + r; let m = max(q, vec2f(0.0)); let l = length(m); let sy = select(-1.0, 1.0, p.y >= 0.0);
    var nr = 0.0; var ny = 0.0;
    if (l > 1e-7) { nr = m.x / l; ny = m.y / l * sy; d = l - r; } else if (q.y >= q.x) { ny = sy; d = q.y - r; } else { nr = 1.0; d = q.x - r; }
    let e = p.xz / max(rr, 1e-7); n = vec3f(nr * e.x, ny, nr * e.y);
  } else {
    let cx = select(0.0, clamp(p.x, -f.half.x, f.half.x), kind == 2u); let e = p - vec3f(cx, 0.0, 0.0); let l = length(e);
    if (l > 1e-7) { n = e / l; } d = l - r;
  }
  return vec4f(rot(f.quat, n), d);
}

@compute @workgroup_size(64) fn solids(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= P.n || inactive(i)) { return; }
  let gr = grp(i); if (gr == G_PLATE) { return; }
  var x = pos[i].xyz; let p0 = prev[i].xyz; var hit = false;
  for (var k = 0u; k < P.nFrames; k++) {
    let f = frames[R.frameBase + k];
    if ((f.flag.x & (1u << gr)) == 0u) { continue; }
    var fp = f.pos.xyz; var pp = f.ppos.xyz; let pi = f.flag.z;
    if (pi > 0u) { fp.y = pos[pi - 1u].y; pp.y = prev[pi - 1u].y; }
    let s = sdf(f, fp, x); let n = s.xyz;
    let rad = select(select(0.02, P.cloth.y + 0.004, gr == G_CLOTH), SKIN, gr < 2u);
    let C = s.w - rad; if (C >= 0.0) { continue; }
    let dn = min(-C, 0.05); hit = true;
    let surf = x - rot(f.pquat, rotInv(f.quat, x - fp)) - pp;
    let r = x - p0 - surf; let tv = r - dot(r, n) * n; let tl = length(tv);
    var mu = P.cloth.x; if (gr < 2u) { mu = JELLY_GRIP * P.bodies[gr * 3u + 1u].x; }
    var fr = 0.0; if (tl > 1e-9) { fr = min(1.0, dn * mu * f.half.w / tl); }
    var share = 1.0;
    if (pi > 0u && abs(n.y) > 0.5) { let wp = rest[pi - 1u].w; share = rest[i].w / (rest[i].w + wp); push3(pi - 1u, vec3f(0.0, -n.y * dn * (1.0 - share), 0.0)); }
    x += n * dn * share - tv * fr;
    if (gr < 2u) { atomicAdd(&stats[1u + gr], 1); if (f.flag.w > 0u) { touch(gr, n); } } else if (gr == G_CLOTH) { atomicAdd(&stats[5], 1); }
  }
  if (hit) { pos[i] = vec4f(x, 0.0); }
}

// ---- 速度更新 ----

@compute @workgroup_size(64) fn finish(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= P.n || inactive(i)) { return; }
  var v = (pos[i].xyz - prev[i].xyz) / P.h; let s = length(v);
  if (s > 16.0) { v *= 16.0 / s; }
  vel[i] = vec4f(v, 0.0);
}

/** 剛体運動を除いた減衰と、重心に対する Newton の衝突則 */
@compute @workgroup_size(1) fn bodyPass() {
  var U: array<vec3f, 2>; let dt = P.h * P.bodies[2].w;
  for (var b = 0u; b < 2u; b++) {
    let o = u32(P.bodies[b * 3u + 2u].x); let e = o + u32(P.bodies[b * 3u + 2u].y);
    var c = vec3f(0.0); var u = vec3f(0.0); var M = 0.0;
    for (var i = o; i < e; i++) { let m = 1.0 / rest[i].w; M += m; c += pos[i].xyz * m; u += vel[i].xyz * m; }
    c /= M; u /= M; U[b] = u;
    let f = 1.0 - exp(-P.bodies[b * 3u].w * dt); if (f < 1e-5) { continue; }
    var L = vec3f(0.0); var dg = vec3f(0.0); var od = vec3f(0.0);
    for (var i = o; i < e; i++) {
      let m = 1.0 / (rest[i].w * M); let r = pos[i].xyz - c; L += m * cross(r, vel[i].xyz - u);
      dg += m * vec3f(r.y * r.y + r.z * r.z, r.z * r.z + r.x * r.x, r.x * r.x + r.y * r.y); od -= m * vec3f(r.x * r.y, r.y * r.z, r.z * r.x);
    }
    let I = mat3x3f(vec3f(dg.x, od.x, od.z), vec3f(od.x, dg.y, od.y), vec3f(od.z, od.y, dg.z));
    let c0 = cross(I[1], I[2]); let c1 = cross(I[2], I[0]); let c2 = cross(I[0], I[1]); let det = dot(I[0], c0);
    var om = vec3f(0.0); if (abs(det) > 1e-12) { om = vec3f(dot(c0, L), dot(c1, L), dot(c2, L)) / det; }
    for (var i = o; i < e; i++) { let v = vel[i].xyz; vel[i] = vec4f(mix(v, u + cross(om, pos[i].xyz - c), f), 0.0); }
  }
  let mA = P.bodies[1].z; let mB = P.bodies[4].z; let eA = P.bodies[1].y; let eB = P.bodies[4].y;
  var dv: array<vec3f, 2>;
  for (var s = 0u; s < 3u; s++) {
    let o = PUSH + s * 4u;
    let q = vec3f(f32(atomicExchange(&stats[o], 0)), f32(atomicExchange(&stats[o + 1u], 0)), f32(atomicExchange(&stats[o + 2u], 0)));
    let cnt = atomicExchange(&stats[o + 3u], 0);
    var u = U[0] - U[1]; var l = bstate[3].n.xyz - bstate[4].n.xyz;
    if (s < 2u) { u = U[s]; l = bstate[3u + s].n.xyz; }
    var st = bstate[s];
    if (cnt > 0) {
      if (st.s.x < 0.5 && length(q) > 1e-3) { let n = normalize(q); st.n = vec4f(n, 0.0); st.s = vec4f(1.0, -dot(l, n), R.time, 0.0); }
    } else if (st.s.x > 0.5) {
      st.s.x = 0.0; let vo = dot(u, st.n.xyz);
      if (st.s.y > 1.1 && vo > 0.05 && R.time - st.s.z < 0.7) {
        if (s < 2u) { dv[s] += st.n.xyz * (select(eB, eA, s == 0u) * st.s.y - vo); }
        else { let d = sqrt(eA * eB) * st.s.y - vo; dv[0] += st.n.xyz * d * mB / (mA + mB); dv[1] -= st.n.xyz * d * mA / (mA + mB); }
      }
    }
    bstate[s] = st;
  }
  for (var b = 0u; b < 2u; b++) {
    bstate[3u + b].n = vec4f(U[b] + dv[b], 0.0);
    if (dot(dv[b], dv[b]) > 0.0) { let o = u32(P.bodies[b * 3u + 2u].x); let e = o + u32(P.bodies[b * 3u + 2u].y); for (var i = o; i < e; i++) { vel[i] = vec4f(vel[i].xyz + dv[b], 0.0); } }
  }
}
