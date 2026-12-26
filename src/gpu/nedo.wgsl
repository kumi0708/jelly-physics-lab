// NeDO (Neural Deformable Optimizer) の GPU 版。solver.wgsl の後ろにつなげて使う。
// ネットワークの構造は公式実装 https://github.com/zhojyu/nedo (Apache-2.0) の network.py を WGSL へ移植したもの。
// 勾配の式は src/nedo/cpu.ts と同じ。重みの並びを表す W_* 定数と、精度を決める型 S, V4, M4 (f16 または f32) は engine/nedo.ts が先頭に付ける。

struct Nedo {
  lame: array<vec4f, 2>,        // [μ, λ, 粘性の時定数, -]
  comp: array<vec4u, 3>,        // 物体ごとの粒子の範囲 [先頭, 個数, ひもの先頭, ひもの個数]
  k: vec4f,                     // 接触の硬さ, 接触距離, 摩擦を滑らかにする速さ, 歩幅の上限
  nTets: u32, nEdges: u32, csrNbr: u32, csrComp: u32,
}
struct Comp { ls: vec4f, rms: f32, on: u32, pad0: u32, pad1: u32 }
struct Plane { n: vec4f, id: array<u32, 12>, b: array<f32, 12> }

@group(0) @binding(20) var<uniform> N: Nedo;
@group(0) @binding(21) var<storage, read_write> grad: array<vec4f>;
@group(0) @binding(22) var<storage, read_write> hist: array<vec4f>;     // [前回の勾配][前回の更新][前ステップの速度]
@group(0) @binding(23) var<storage, read_write> comps: array<Comp>;
@group(0) @binding(24) var<storage, read> weights: array<M4>;
@group(0) @binding(25) var<storage, read_write> hid: array<V4>;         // [特徴][正規化した特徴][出力の特徴] × 24
@group(0) @binding(26) var<storage, read_write> dirs: array<vec4f>;
@group(0) @binding(27) var<storage, read> csr: array<u32>;              // [行の先頭 n+1][隣接][物体番号]
@group(0) @binding(28) var<storage, read_write> dm: array<vec4f>;       // 静止形状の逆行列の列 × 3 (後半は初期値)
@group(0) @binding(29) var<storage, read_write> inert: array<vec4f>;    // 慣性の目標, w: 0 自由 / 1 固定 / 2 + プレートの粒子番号
@group(0) @binding(30) var<storage, read_write> planes: array<Plane>;
@group(0) @binding(31) var<storage, read> springK: array<f32>;

const GS = 1048576.0;       // 勾配の固定小数点 (2^20)
const PIN_K = 1e4;
const HARDEN = 9.0;         // ゼリーのひずみ硬化 (塑性のない材質だけ)

fn compOf(i: u32) -> u32 { return csr[N.csrComp + i]; }
fn addG(i: u32, g: vec3f) {
  let q = vec3i(round(clamp(g, vec3f(-900.0), vec3f(900.0)) * GS));
  atomicAdd(&acc[i * 4u], q.x); atomicAdd(&acc[i * 4u + 1u], q.y); atomicAdd(&acc[i * 4u + 2u], q.z);
}
/** プレート (y だけ動く) の勾配と 2 階微分 */
fn addPlate(i: u32, g: f32, hs: f32) { atomicAdd(&acc[i * 4u + 1u], i32(round(clamp(g, -900.0, 900.0) * GS))); atomicAdd(&acc[i * 4u], i32(round(hs * 64.0))); }
fn slipForce(load: f32, tl: f32) -> f32 { let r = min(tl / (N.k.z * P.h), 1.0); return load * r * (2.0 - r); }

// ---- 1 ステップの準備 ----

@compute @workgroup_size(64) fn nPrepare(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= P.n || inactive(i)) { return; }
  let gr = grp(i); let x = pos[i].xyz; let v = vel[i].xyz; let o = 2u * P.n + i; let vp = hist[o].xyz; let g = -P.gravity;
  hist[o] = vec4f(v, 0.0);
  if (gr == G_PLATE) {
    let f = frames[R.frameBase + u32(rest[i].x)]; let vy = (v.y + f.dyn.x * P.h) * exp(-f.dyn.y * P.h);
    prev[i] = vec4f(f.ppos.x, x.y, f.ppos.z, prev[i].w); inert[i] = vec4f(f.pos.x, x.y + vy * P.h, f.pos.z, 1.0);
    pos[i] = vec4f(f.pos.x, clamp(x.y + vy * P.h, f.dyn.z, f.dyn.w), f.pos.z, 0.0); return;
  }
  let t = x + v * (exp(-select(0.03, 0.9, gr == G_CLOTH) * P.h) * P.h); let b = P.bounds.xyz;
  prev[i] = vec4f(x, prev[i].w); inert[i] = vec4f(t, 0.0);
  // 自由落下しているときだけ重力ぶん先へ進めて始める (公式の initialization: adaptive)
  let dy = clamp((vp.y - v.y) * P.h, 0.0, g * P.h * P.h);
  pos[i] = vec4f(clamp(t.x, -b.x, b.x), min(t.y - dy, b.y), clamp(t.z, -b.z, b.z), 0.0);
}

/** 硬い固定は位置の指定として扱う。固定が外れた瞬間に自由落下から始められるよう、速度の履歴も合わせる */
@compute @workgroup_size(64) fn nPins(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= R.count) { return; }
  let a = attach[id.x]; if (a.i < 0 || a.k < PIN_K) { return; }
  let f = frames[R.frameBase + a.frame]; let i = u32(a.i); if (f.flag.y == 0u || inactive(i)) { return; }
  var fp = f.pos.xyz; var tag = 1.0;
  if (f.flag.z > 0u) { fp.y = pos[f.flag.z - 1u].y; tag = 2.0 + f32(f.flag.z - 1u); }
  pos[i] = vec4f(rot(f.quat, a.local.xyz) + fp, 0.0); inert[i].w = tag;
  hist[2u * P.n + i].y -= P.gravity * P.h;
}

/** 点と表面の接触を、法線と配分を固定した平面として記録する。間隔 = n·(x_i − Σ b_k x_k) + n.w */
@compute @workgroup_size(64) fn nSurf(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= P.ropeOffset) { return; }
  planes[i * 2u].n = vec4f(0.0); planes[i * 2u + 1u].n = vec4f(0.0);
  let cloth = i >= P.clothOffset; if (inactive(i) || (!cloth && nrm[i].w < 0.5)) { return; }
  let x = pos[i].xyz; let own = grp(i);
  for (var body = 0u; body < 2u; body++) {
    if (body == own) { continue; }
    let rad = P.bodies[body * 3u + 1u].w; let ir2 = 1.0 / (rad * rad);
    let c0 = cellOf(x - rad, CELL); let c1 = cellOf(x + rad, CELL);
    var ids: array<u32, 12>; var ws: array<f32, 12>; var cnt = 0u;
    for (var a = c0.x; a <= c1.x; a++) { for (var b = c0.y; b <= c1.y; b++) { for (var c = c0.z; c <= c1.z; c++) {
      var j = atomicLoad(&heads[hash(vec3i(a, b, c))]);
      for (var guard = 0; j >= 0 && guard < 256; guard++) {
        let u = u32(j);
        if (grp(u) == body && all(cellOf(pos[u].xyz, CELL) == vec3i(a, b, c))) {
          let d = x - pos[u].xyz; let t = 1.0 - dot(d, d) * ir2;
          if (t > 0.0) {
            let w = t * t * t;
            if (cnt < 12u) { ids[cnt] = u; ws[cnt] = w; cnt++; }
            else { var lo = 0u; for (var q = 1u; q < 12u; q++) { if (ws[q] < ws[lo]) { lo = q; } } if (w > ws[lo]) { ids[lo] = u; ws[lo] = w; } }
          }
        }
        j = next[u];
      }
    } } }
    if (cnt < 2u) { continue; }
    var sw = 0.0; var pc = vec3f(0.0); var nc = vec3f(0.0); var dp = 0.0;
    for (var q = 0u; q < cnt; q++) { let w = ws[q]; let u = ids[q]; sw += w; pc += w * pos[u].xyz; nc += w * nrm[u].xyz; dp += w * dot(nrm[u].xyz, x - pos[u].xyz); }
    let nl = length(nc) / sw; if (sw < 1e-3 || nl < 0.25) { continue; }
    let n = nc / (sw * nl); if (!cloth && dot(nrm[i].xyz, n) > 0.35) { continue; }
    let flt = dot(n, x - pc / sw); let gap = 0.5 * (flt + dp / (sw * nl)) - select(SKIN * 1.7, SKIN + P.cloth.y, cloth);
    if (gap > 0.35) { continue; }
    let o = i * 2u + body; planes[o].n = vec4f(n, gap - flt);
    for (var q = 0u; q < 12u; q++) { planes[o].id[q] = select(i, ids[q], q < cnt); planes[o].b[q] = select(0.0, ws[q] / sw, q < cnt); }
  }
}

// ---- 増分ポテンシャルの勾配 ----

/** Stable Neo-Hookean。公式の nedo/energy/tet.py と同じ式 */
@compute @workgroup_size(64) fn nTets(@builtin(global_invocation_id) id: vec3u) {
  let t = id.x; if (t >= N.nTets) { return; }
  let e = tets[t]; let s = P.bodies[e.body * 3u].z; let mu = N.lame[e.body].x; let lam = N.lame[e.body].y;
  let a = pos[e.i.x].xyz; let D = mat3x3f(pos[e.i.y].xyz - a, pos[e.i.z].xyz - a, pos[e.i.w].xyz - a);
  let B = mat3x3f(dm[t * 3u].xyz, dm[t * 3u + 1u].xyz, dm[t * 3u + 2u].xyz) * (1.0 / s);
  let F = D * B; let c0 = cross(F[1], F[2]); let c1 = cross(F[2], F[0]); let c2 = cross(F[0], F[1]);
  let p = lam * (dot(F[0], c0) - 1.0 - mu / lam);
  let H = (mu * F + p * mat3x3f(c0, c1, c2)) * transpose(B) * (e.v0 * s * s * s);
  addG(e.i.y, H[0]); addG(e.i.z, H[1]); addG(e.i.w, H[2]); addG(e.i.x, -(H[0] + H[1] + H[2]));
}

/** 布とひものばね。ゼリーの辺は、粘性と、大きく変形するほど硬くなるひずみ硬化だけを受け持つ */
@compute @workgroup_size(64) fn nEdges(@builtin(global_invocation_id) id: vec3u) {
  let k = id.x; if (k >= N.nEdges) { return; }
  let e = edges[k]; if (inactive(e.i)) { return; }
  let d = pos[e.i].xyz - pos[e.j].xyz; let l = length(d) + 1e-9; let n = d / l;
  let rel = dot(n, d - prev[e.i].xyz + prev[e.j].xyz) * P.mats[e.mat * 2u].y / P.h;
  let rl = e.rest0 * P.mats[e.mat * 2u].z; var C = l - rl;
  if (e.mat < 2u) { let st = clamp(C / rl, -1.0, 1.2); C = select(0.0, HARDEN * st * st * rl * st, P.mats[e.mat * 2u].w <= 0.0); }
  let f = n * (springK[k] * (rel + C));
  addG(e.i, f); addG(e.j, -f);
}

@compute @workgroup_size(64) fn nPlanes(@builtin(global_invocation_id) id: vec3u) {
  let q = id.x; let i = q / 2u; if (i >= P.ropeOffset || inactive(i)) { return; }
  let c = planes[q]; if (dot(c.n.xyz, c.n.xyz) < 0.5) { return; }
  var r = pos[i].xyz; var u = r - prev[i].xyz;
  for (var k = 0u; k < 12u; k++) { let b = c.b[k]; if (b > 0.0) { let j = c.id[k]; r -= b * pos[j].xyz; u -= b * (pos[j].xyz - prev[j].xyz); } }
  let pen = N.k.y - dot(c.n.xyz, r) - c.n.w; if (pen <= 0.0) { return; }
  let cloth = i >= P.clothOffset; let muB = P.bodies[(q & 1u) * 3u + 1u].x;
  let load = N.k.x / (P.h * P.h * rest[i].w) * (pen / N.k.y) * min(pen, 0.05) * select(0.5, 1.0, cloth);
  let mu = select(sqrt(P.bodies[1].x * P.bodies[4].x), GRIP * sqrt(P.cloth.x * muB), cloth);
  let t = u - dot(u, c.n.xyz) * c.n.xyz; let tl = length(t) + 1e-9;
  let f = t * (slipForce(mu * load, tl) / tl) - load * c.n.xyz;
  addG(i, f); for (var k = 0u; k < 12u; k++) { if (c.b[k] > 0.0) { addG(c.id[k], -c.b[k] * f); } }
}

@compute @workgroup_size(64) fn nAttach(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= R.count) { return; }
  let a = attach[id.x]; if (a.i < 0 || a.k >= PIN_K) { return; }
  let f = frames[R.frameBase + a.frame]; let i = u32(a.i); if (f.flag.y == 0u || inactive(i) || inert[i].w > 0.5) { return; }
  addG(i, min(a.k, 30.0 / (P.h * P.h * rest[i].w)) * (pos[i].xyz - rot(f.quat, a.local.xyz) - f.pos.xyz));
}

@compute @workgroup_size(64) fn nVertex(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= P.n) { return; }
  let gr = grp(i); if (gr == G_PLATE) { grad[i] = vec4f(0.0); return; }
  var g = vec3f(f32(atomicExchange(&acc[i * 4u], 0)), f32(atomicExchange(&acc[i * 4u + 1u], 0)), f32(atomicExchange(&acc[i * 4u + 2u], 0))) / GS;
  if (inactive(i)) { grad[i] = vec4f(0.0); return; }
  let x = pos[i].xyz; let mh = 1.0 / (rest[i].w * P.h * P.h); let tag = inert[i].w;
  if (tag > 0.5) {
    // プレートに固定した節点が受ける力は、そのままプレートへ伝わる
    if (tag > 1.5) { addPlate(u32(tag) - 2u, g.y - P.gravity / rest[i].w, mh + 8.0 * N.lame[gr].x * P.bodies[gr * 3u + 2u].z * P.bodies[gr * 3u].z); }
    grad[i] = vec4f(0.0); return;
  }
  g += mh * (x - inert[i].xyz); g.y -= P.gravity / rest[i].w;
  let rad = select(select(0.02, P.cloth.y + 0.004, gr == G_CLOTH), SKIN, gr < 2u);
  for (var k = 0u; k < P.nFrames; k++) {
    let f = frames[R.frameBase + k]; if ((f.flag.x & (1u << gr)) == 0u) { continue; }
    var fp = f.pos.xyz; var pp = f.ppos.xyz; let pi = f.flag.z; if (pi > 0u) { fp.y = pos[pi - 1u].y; pp.y = prev[pi - 1u].y; }
    let s = sdf(f, fp, x); let pen = N.k.y - s.w + rad; if (pen <= 0.0) { continue; }
    let load = N.k.x * mh * (pen / N.k.y) * min(pen, 0.05);
    let u = rot(f.pquat, rotInv(f.quat, x - fp)) + pp - prev[i].xyz; let t = u - dot(u, s.xyz) * s.xyz; let tl = length(t) + 1e-9;
    var mu = P.cloth.x; if (gr < 2u) { mu = JELLY_GRIP * P.bodies[gr * 3u + 1u].x; }
    g += t * (slipForce(mu * f.half.w * load, tl) / tl) - load * s.xyz;
    if (pi > 0u) { addPlate(pi - 1u, load * s.y, 2.0 * load / pen); }
  }
  grad[i] = vec4f(g, 0.0);
}

/** プレートは高さだけの 1 変数なので Newton 法で直接解く。動いた量は dirs.y に残す */
@compute @workgroup_size(16) fn nPlate(@builtin(global_invocation_id) id: vec3u) {
  let f = frames[R.frameBase + id.x]; if (id.x >= P.nFrames || f.flag.z == 0u) { return; }
  let i = f.flag.z - 1u; let mh = 1.0 / (rest[i].w * P.h * P.h);
  let hs = f32(atomicExchange(&acc[i * 4u], 0)) / 64.0 + mh; let g = f32(atomicExchange(&acc[i * 4u + 1u], 0)) / GS + mh * (pos[i].y - inert[i].y);
  let y = clamp(pos[i].y - clamp(g / hs, -N.k.w, N.k.w), f.dyn.z, f.dyn.w); dirs[i] = vec4f(0.0, y - pos[i].y, 0.0, 0.0); pos[i].y = y;
}

// ---- ネットワーク ----

var<workgroup> wa: array<V4, 96>;
var<workgroup> wb: array<V4, 96>;
var<workgroup> wm: array<V4, 384>;
var<workgroup> wp: array<V4, 384>;
var<workgroup> ws: array<vec2f, 4>;
var<workgroup> wr: array<vec2f, 64>;

fn nodeAt(c: u32, k: u32) -> u32 { let r = N.comp[c]; if (k < r.y) { return r.x + k; } return r.z + k - r.y; }
fn vecAt(o: u32, r: u32) -> V4 { return weights[o + r / 4u][r % 4u]; }
fn softClip(v: vec3f) -> vec3f { return 10.0 * tanh(clamp(v * 0.1, vec3f(-9.0), vec3f(9.0))); }
fn silu(u: V4) -> V4 { let v = vec4f(u); return V4(v / (1.0 + exp(-clamp(v, vec4f(-60.0), vec4f(60.0))))); }
fn gelu(u: V4) -> V4 {
  let v = vec4f(u);
  // erf を使う正確な GELU
  let x = v * 0.70710678; let z = min(abs(x), vec4f(6.0)); let t = 1.0 / (1.0 + 0.5 * z);
  let c = t * exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return V4(0.5 * v * select(c, 2.0 - c, x >= vec4f(0.0)));
}
fn mulA(o: u32, r: u32, q: u32) -> V4 { var s = vecAt(o + 576u, r); for (var c = 0u; c < 24u; c++) { s += weights[o + r * 24u + c] * wa[q * 24u + c]; } return s; }
/** wb の 96 要素の平均と 1/標準偏差 */
fn stat(q: u32) {
  var m = 0.0; for (var c = 0u; c < 24u; c++) { m += dot(vec4f(wb[q * 24u + c]), vec4f(1.0)); } m /= 96.0;
  var v = 0.0; for (var c = 0u; c < 24u; c++) { let d = vec4f(wb[q * 24u + c]) - m; v += dot(d, d); }
  ws[q] = vec2f(m, inverseSqrt(v / 96.0 + 1e-5));
}
fn norm(o: u32, v: V4, q: u32, r: u32) -> V4 { return V4((vec4f(v) - ws[q].x) * ws[q].y) * vecAt(o, r) + vecAt(o + 6u, r); }

/** 物体ごとの勾配の二乗平均平方根 */
@compute @workgroup_size(64) fn nNorm(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) l: u32) {
  let c = wg.x; let n = N.comp[c].y + N.comp[c].w; var s = 0.0; var free = 0.0;
  for (var k = l; k < n; k += 64u) { let i = nodeAt(c, k); if (!inactive(i) && inert[i].w < 0.5) { free += 1.0; s += dot(grad[i].xyz, grad[i].xyz); } }
  wr[l] = vec2f(s, free); workgroupBarrier();
  if (l == 0u) {
    var t = vec2f(0.0); for (var k = 0u; k < 64u; k++) { t += wr[k]; }
    let rms = max(sqrt(t.x / max(1.0, t.y * 3.0)), 1e-20); comps[c].rms = rms; comps[c].on = select(0u, 1u, t.y > 0.0);
    if (c < 2u && R.count > 0u) { atomicStore(&stats[18u + R.count * 2u + c], bitcast<i32>(rms)); }
  }
}

/** 4 頂点ずつ処理する。1 起動 = 4 行 */
@compute @workgroup_size(96) fn nEncode(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) l: u32) {
  let q = l / 24u; let r = l % 24u; let i = wg.x * 4u + q; let ok = i < P.n && grp(min(i, P.n - 1u)) != G_PLATE && !inactive(i);
  var h = V4();
  if (ok) {
    let c = compOf(i); let pin = inert[i].w > 0.5; let ir = 1.0 / comps[c].rms;
    var a = vec3f(0.0); var b = a; var d = a;
    if (!pin) { a = softClip(grad[i].xyz * ir); b = softClip(clamp(hist[i].xyz * ir, vec3f(-1e6), vec3f(1e6))); d = softClip(hist[P.n + i].xyz / max(exp(comps[c].ls.xyz), vec3f(1e-20))); }
    wa[l] = silu(weights[W_ENC0 + r * 3u] * V4(vec4f(a, b.x)) + weights[W_ENC0 + r * 3u + 1u] * V4(vec4f(b.yz, d.xy)) + weights[W_ENC0 + r * 3u + 2u] * V4(vec4f(d.z, 0.0, 0.0, 0.0)) + vecAt(W_ENC0 + 72u, r));
  }
  workgroupBarrier();
  if (ok) { h = mulA(W_ENC1, r, q); wb[l] = h; hid[i * 24u + r] = h; }
  workgroupBarrier();
  if (ok && r == 0u) { stat(q); }
  workgroupBarrier();
  if (ok) { hid[(P.n + i) * 24u + r] = norm(W_NORM1, h, q, r); }
}

@compute @workgroup_size(96) fn nBlock(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) l: u32) {
  let q = l / 24u; let r = l % 24u; let i = wg.x * 4u + q; let ok = i < P.n && compOf(min(i, P.n - 1u)) < 3u && !inactive(i);
  var x = V4();
  if (ok) {
    let e0 = csr[i]; let e1 = csr[i + 1u]; var s = V4();
    for (var e = e0; e < e1; e++) { s += hid[(P.n + csr[N.csrNbr + e]) * 24u + r]; }
    wa[l] = s / S(e1 - e0);
  }
  workgroupBarrier();
  if (ok) { x = hid[i * 24u + r] + mulA(W_PROJ, r, q); wb[l] = x; }
  workgroupBarrier();
  if (ok && r == 0u) { stat(q); }
  workgroupBarrier();
  if (ok) { wa[l] = norm(W_NORM2, x, q, r); }
  workgroupBarrier();
  // 計算量の 7 割を占める 2 層は、重みを 1 回読むごとに 4 頂点ぶん掛ける
  let live = wg.x * 4u < P.n && (!inactive(wg.x * 4u) || !inactive(wg.x * 4u + 3u));
  if (live) {
    let b = vecAt(W_MLP0 + 2304u, l); var s0 = b; var s1 = b; var s2 = b; var s3 = b; let o = W_MLP0 + l * 24u;
    for (var c = 0u; c < 24u; c++) { let m = weights[o + c]; s0 += m * wa[c]; s1 += m * wa[24u + c]; s2 += m * wa[48u + c]; s3 += m * wa[72u + c]; }
    wm[l] = gelu(s0); wm[96u + l] = gelu(s1); wm[192u + l] = gelu(s2); wm[288u + l] = gelu(s3);
  }
  workgroupBarrier();
  if (live) {
    var s0 = V4(); var s1 = s0; var s2 = s0; var s3 = s0; let o = W_MLP1 + r * 96u;
    for (var c = q * 24u; c < q * 24u + 24u; c++) { let m = weights[o + c]; s0 += m * wm[c]; s1 += m * wm[96u + c]; s2 += m * wm[192u + c]; s3 += m * wm[288u + c]; }
    wp[l] = s0; wp[96u + l] = s1; wp[192u + l] = s2; wp[288u + l] = s3;
  }
  workgroupBarrier();
  if (ok) { let o = q * 96u + r; x += vecAt(W_MLP1 + 2304u, r) + wp[o] + wp[o + 24u] + wp[o + 48u] + wp[o + 72u]; wb[l] = x; }
  workgroupBarrier();
  if (ok && r == 0u) { stat(q); }
  workgroupBarrier();
  if (ok) { let y = norm(W_NORMOUT, x, q, r); wa[l] = y; hid[(2u * P.n + i) * 24u + r] = y; }
  workgroupBarrier();
  if (ok) { wb[l] = silu(mulA(W_DIR0, r, q)); }
  workgroupBarrier();
  if (ok && r == 0u) { var s = vecAt(W_DIR1 + 24u, 0u); for (var c = 0u; c < 24u; c++) { s += weights[W_DIR1 + c] * wb[q * 24u + c]; } dirs[i] = vec4f(tanh(clamp(vec3f(s.xyz), vec3f(-9.0), vec3f(9.0))), 0.0); }
}

/** 物体全体の平均特徴から、歩幅の対数を更新する */
@compute @workgroup_size(96) fn nScale(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) l: u32) {
  let c = wg.x; let part = l / 24u; let r = l % 24u; let n = N.comp[c].y + N.comp[c].w; let on = comps[c].on == 1u;
  if (on) { var s = vec4f(0.0); for (var k = part; k < n; k += 4u) { s += vec4f(hid[(2u * P.n + nodeAt(c, k)) * 24u + r]); } wb[l] = V4(s / f32(n)); }
  workgroupBarrier();
  if (on && part == 0u) { wa[r] = wb[r] + wb[r + 24u] + wb[r + 48u] + wb[r + 72u]; }
  workgroupBarrier();
  if (on && part == 0u) { let v = silu(mulA(W_SC0, r, 0u)); wm[r] = v; }
  workgroupBarrier();
  if (on && l == 0u) {
    var s = vecAt(W_SC1 + 24u, 0u); for (var k = 0u; k < 24u; k++) { s += weights[W_SC1 + k] * wm[k]; }
    comps[c].ls = vec4f(max(comps[c].ls.xyz + 2.0 * tanh(clamp(vec3f(s.xyz) * 0.5, vec3f(-9.0), vec3f(9.0))) - 1.0, vec3f(-20.0)), 0.0);
  }
}

@compute @workgroup_size(64) fn nApply(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= P.n || inactive(i) || grp(i) == G_PLATE) { return; }
  let tag = inert[i].w; var u = vec3f(0.0); let c = comps[compOf(i)];
  if (tag < 0.5 && c.on == 1u) { u = exp(c.ls.xyz) * dirs[i].xyz; }
  hist[i] = grad[i]; hist[P.n + i] = vec4f(u, 0.0);
  if (tag > 1.5) { u.y = dirs[u32(tag) - 2u].y; }
  pos[i] = vec4f(pos[i].xyz + u, 0.0);
}
@compute @workgroup_size(3) fn nCap(@builtin(local_invocation_index) c: u32) { comps[c].ls = min(comps[c].ls, vec4f(log(N.k.w))); }

// ---- 塑性変形: 降伏したひずみの一部を静止形状へ移す ----

fn inv3(m: mat3x3f) -> mat3x3f { let a = cross(m[1], m[2]); let b = cross(m[2], m[0]); let c = cross(m[0], m[1]); return transpose(mat3x3f(a, b, c)) * (1.0 / dot(m[0], a)); }
@compute @workgroup_size(64) fn nPlastic(@builtin(global_invocation_id) id: vec3u) {
  let t = id.x; if (t >= N.nTets) { return; }
  let e = tets[t]; let rate = P.mats[e.body * 2u].w * P.h; if (rate <= 0.0) { return; }
  let s = P.bodies[e.body * 3u].z; let a = pos[e.i.x].xyz; let o = t * 3u;
  let B = mat3x3f(dm[o].xyz, dm[o + 1u].xyz, dm[o + 2u].xyz);
  let F = mat3x3f(pos[e.i.y].xyz - a, pos[e.i.z].xyz - a, pos[e.i.w].xyz - a) * B * (1.0 / s);
  if (determinant(F) < 0.15) { return; }
  var Q = F; for (var k = 0; k < 6; k++) { Q = 0.5 * (Q + transpose(inv3(Q))); }
  let I = mat3x3f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0); let E = transpose(Q) * F - I;
  let dev = sqrt((dot(E[0], E[0]) + dot(E[1], E[1]) + dot(E[2], E[2])) / 3.0); let yl = P.mats[e.body * 2u + 1u].x;
  if (dev <= yl) { return; }
  let G = I + min(0.5, rate * (1.0 - yl / dev)) * E; let w = B * inv3(G) * pow(determinant(G), 1.0 / 3.0);
  let o0 = (N.nTets + t) * 3u; let was = dot(dm[o0].xyz, dm[o0].xyz) + dot(dm[o0 + 1u].xyz, dm[o0 + 1u].xyz) + dot(dm[o0 + 2u].xyz, dm[o0 + 2u].xyz);
  // 元の形から離れすぎた要素はそれ以上流さない
  if (dot(w[0], w[0]) + dot(w[1], w[1]) + dot(w[2], w[2]) > 4.0 * was) { return; }
  dm[o] = vec4f(w[0], 0.0); dm[o + 1u] = vec4f(w[1], 0.0); dm[o + 2u] = vec4f(w[2], 0.0);
}
