// Pure WebGPU WGSL Inference Engine for Qwen3.5-0.8B-4bit + Real RegisterLoRA Hooks
// Zero external ML runtime dependencies. Runs 24 hybrid layers (18 GatedDeltaNet + 6 GQA)
// with exact prefix early-exit at layer 19 on ingest, and L19/L22/final readbacks on query.

import { unitL2ScaleSeq } from './register_lora.js';

const D_MODEL = 1024;
const INTERMEDIATE = 3584;
const VOCAB_SIZE = 248320;
const NUM_LAYERS = 24;
const TAP_LAYER = 19;

// Full Attention (layers 3, 7, 11, 15, 19, 23)
const FA_Q_HEADS = 8;
const FA_KV_HEADS = 2;
const FA_HEAD_DIM = 256;
const FA_ROTARY_DIM = 64;
const ROPE_THETA = 10000000.0;

// GatedDeltaNet Linear Attention (other 18 layers)
const GDN_HEADS = 16;
const GDN_DIM = 128;
const GDN_CONV_DIM = 6144;
const GDN_CONV_K = 4;

const MAX_SEQ = 512; // per single chunk or query generation buffer

// ==================== WGSL COMPUTE SHADERS ====================

const WGSL_COMMON = /* wgsl */ `
fn bf16_from_u32(packed: u32, is_high: bool) -> f32 {
  let bits = select(packed & 0xFFFFu, packed >> 16u, is_high);
  return bitcast<f32>(bits << 16u);
}
fn read_bf16(arr_val: u32, idx: u32) -> f32 {
  return bf16_from_u32(arr_val, (idx & 1u) != 0u);
}
fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-x));
}
fn sigmoid(x: f32) -> f32 {
  return 1.0 / (1.0 + exp(-x));
}
fn softplus(x: f32) -> f32 {
  if (x > 20.0) { return x; }
  return log(1.0 + exp(x));
}
`;

// 1. Q4 Embedding Lookup: ids[T] -> out[T, 1024]
const SHADER_EMBED = WGSL_COMMON + /* wgsl */ `
struct Params { T: u32, D: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read> w_q4: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<u32>;
@group(0) @binding(4) var<storage, read> biases: array<u32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let d = gid.x;
  let t = gid.y;
  if (t >= p.T || d >= p.D) { return; }
  let tok = ids[t];
  let word_idx = tok * (p.D / 8u) + (d >> 3u);
  let nib = (w_q4[word_idx] >> ((d & 7u) * 4u)) & 0xFu;
  let g_idx = tok * (p.D / 64u) + (d >> 6u);
  let sc = read_bf16(scales[g_idx >> 1u], g_idx);
  let bi = read_bf16(biases[g_idx >> 1u], g_idx);
  out[t * p.D + d] = f32(nib) * sc + bi;
}
`;

// 2. Q4 Affine MatMul: Y[T, N] = X[T, K] @ dequant(W[N, K/8], S[N, K/64], B[N, K/64])^T
// 2D workgroup over N (up to 248,320 rows!) and T along workgroup.z; 64 threads reduce across K
const SHADER_Q4_MATMUL = WGSL_COMMON + /* wgsl */ `
struct Params { T: u32, N: u32, K: u32, grid_x: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<u32>;
@group(0) @binding(3) var<storage, read> S: array<u32>;
@group(0) @binding(4) var<storage, read> B: array<u32>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;

var<workgroup> sh_acc: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let row = wid.y * p.grid_x + wid.x;
  let t = wid.z;
  let tid = lid.x;
  if (row >= p.N || t >= p.T) { return; }

  let k_words = p.K >> 3u;
  let k_groups = p.K >> 6u;
  let w_row = row * k_words;
  let s_row = row * k_groups;
  let x_row = t * p.K;

  var acc: f32 = 0.0;
  for (var wi = tid; wi < k_words; wi += 64u) {
    let packed = W[w_row + wi];
    let g = wi >> 3u; // 8 u32 words = 64 weights = 1 quant group
    let sb_idx = s_row + g;
    let sc = read_bf16(S[sb_idx >> 1u], sb_idx);
    let bi = read_bf16(B[sb_idx >> 1u], sb_idx);
    let xb = x_row + (wi << 3u);

    let w0 = f32((packed      ) & 0xFu) * sc + bi;
    let w1 = f32((packed >> 4u) & 0xFu) * sc + bi;
    let w2 = f32((packed >> 8u) & 0xFu) * sc + bi;
    let w3 = f32((packed >> 12u) & 0xFu) * sc + bi;
    let w4 = f32((packed >> 16u) & 0xFu) * sc + bi;
    let w5 = f32((packed >> 20u) & 0xFu) * sc + bi;
    let w6 = f32((packed >> 24u) & 0xFu) * sc + bi;
    let w7 = f32((packed >> 28u) & 0xFu) * sc + bi;

    acc += X[xb    ] * w0 + X[xb + 1u] * w1 + X[xb + 2u] * w2 + X[xb + 3u] * w3
         + X[xb + 4u] * w4 + X[xb + 5u] * w5 + X[xb + 6u] * w6 + X[xb + 7u] * w7;
  }

  sh_acc[tid] = acc;
  workgroupBarrier();
  if (tid < 32u) { sh_acc[tid] += sh_acc[tid + 32u]; }
  workgroupBarrier();
  if (tid < 16u) { sh_acc[tid] += sh_acc[tid + 16u]; }
  workgroupBarrier();
  if (tid < 8u) { sh_acc[tid] += sh_acc[tid + 8u]; }
  workgroupBarrier();
  if (tid < 4u) { sh_acc[tid] += sh_acc[tid + 4u]; }
  workgroupBarrier();
  if (tid < 2u) { sh_acc[tid] += sh_acc[tid + 2u]; }
  workgroupBarrier();
  if (tid == 0u) {
    Y[t * p.N + row] = sh_acc[0] + sh_acc[1];
  }
}
`;

// 3. RMSNorm: Y[row, d] = rmsnorm(X[row, d]) * W[d] (weights in mlx-community Qwen3.5 already include +1.0)
const SHADER_RMSNORM = /* wgsl */ `
struct Params { rows: u32, D: u32, eps: f32, _p0: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

var<workgroup> sh_ss: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let r = wid.x;
  let tid = lid.x;
  if (r >= p.rows) { return; }
  let base = r * p.D;
  var ss: f32 = 0.0;
  for (var d = tid; d < p.D; d += 128u) {
    let v = X[base + d];
    ss += v * v;
  }
  sh_ss[tid] = ss;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (tid < s) { sh_ss[tid] += sh_ss[tid + s]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(sh_ss[0] / f32(p.D) + p.eps);
  for (var d = tid; d < p.D; d += 128u) {
    Y[base + d] = X[base + d] * inv * W[d];
  }
}
`;

// 4. Elementwise ops: mode 0 = residual add (Y += X), mode 1 = SwiGLU (Y = silu(X) * Y)
const SHADER_ELEMWISE = WGSL_COMMON + /* wgsl */ `
struct Params { n: u32, mode: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read_write> B: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  if (p.mode == 0u) {
    B[i] = B[i] + A[i];
  } else {
    B[i] = silu(A[i]) * B[i];
  }
}
`;

// 5. GatedDeltaNet Depthwise Causal Conv1D (k=4, 6144 ch) + SiLU + update conv_state[3, 6144]
const SHADER_GDN_CONV = WGSL_COMMON + /* wgsl */ `
struct Params { T: u32, C: u32, use_state: u32, save_state: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> qkv_in: array<f32>;      // [T, C]
@group(0) @binding(2) var<storage, read> conv_w: array<f32>;      // [C, 4]
@group(0) @binding(3) var<storage, read_write> conv_st: array<f32>; // [3, C]
@group(0) @binding(4) var<storage, read_write> qkv_out: array<f32>; // [T, C]

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= p.C) { return; }

  let w0 = conv_w[c * 4u + 0u];
  let w1 = conv_w[c * 4u + 1u];
  let w2 = conv_w[c * 4u + 2u];
  let w3 = conv_w[c * 4u + 3u];

  var s0: f32 = 0.0;
  var s1: f32 = 0.0;
  var s2: f32 = 0.0;
  if (p.use_state != 0u) {
    s0 = conv_st[0u * p.C + c];
    s1 = conv_st[1u * p.C + c];
    s2 = conv_st[2u * p.C + c];
  }

  for (var t = 0u; t < p.T; t++) {
    let x = qkv_in[t * p.C + c];
    let acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
    qkv_out[t * p.C + c] = silu(acc);
    s0 = s1;
    s1 = s2;
    s2 = x;
  }

  if (p.save_state != 0u) {
    conv_st[0u * p.C + c] = s0;
    conv_st[1u * p.C + c] = s1;
    conv_st[2u * p.C + c] = s2;
  }
}
`;

// 6. GatedDeltaNet Recurrent Delta Rule + RMSNormGated (exact mirror of mlx_lm/models/gated_delta.py)
// Workgroups: (1, 128, 16) -> 2048 workgroups of 32 threads; state[4] stays in registers across t=0..T-1!
const SHADER_GDN_RULE = WGSL_COMMON + /* wgsl */ `
struct Params { T: u32, use_state: u32, save_state: u32, _p0: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;     // [T, 6144] -> Q[2048] | K[2048] | V[2048]
@group(0) @binding(2) var<storage, read> a_in: array<f32>;    // [T, 16]
@group(0) @binding(3) var<storage, read> b_in: array<f32>;    // [T, 16]
@group(0) @binding(4) var<storage, read> a_log: array<f32>;   // [16]
@group(0) @binding(5) var<storage, read> dt_bias: array<f32>; // [16]
@group(0) @binding(6) var<storage, read_write> rec_st: array<f32>; // [16, 128, 128] (hv, dv, dk)
@group(0) @binding(7) var<storage, read_write> y_out: array<f32>;  // [T, 2048]

var<workgroup> sh_red: array<f32, 32>;
var<workgroup> sh_qnorm: array<f32, 32>;
var<workgroup> sh_knorm: array<f32, 32>;

@compute @workgroup_size(32)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let dv = wid.y; // 0..127
  let hv = wid.z; // 0..15
  let tid = lid.x; // 0..31 -> owns dk = tid*4 .. tid*4+3

  let st_base = (hv * 128u + dv) * 128u + tid * 4u;
  var s0: f32 = 0.0;
  var s1: f32 = 0.0;
  var s2: f32 = 0.0;
  var s3: f32 = 0.0;
  if (p.use_state != 0u) {
    s0 = rec_st[st_base + 0u];
    s1 = rec_st[st_base + 1u];
    s2 = rec_st[st_base + 2u];
    s3 = rec_st[st_base + 3u];
  }

  let neg_exp_a = -exp(a_log[hv]);
  let dt_b = dt_bias[hv];
  let inv_sqrt_d = 0.0883883476; // 1 / sqrt(128)

  for (var t = 0u; t < p.T; t++) {
    let q_base = t * 6144u + hv * 128u + tid * 4u;
    let k_base = t * 6144u + 2048u + hv * 128u + tid * 4u;
    let v_val = qkv[t * 6144u + 4096u + hv * 128u + dv];

    var q0 = qkv[q_base + 0u]; var q1 = qkv[q_base + 1u]; var q2 = qkv[q_base + 2u]; var q3 = qkv[q_base + 3u];
    var k0 = qkv[k_base + 0u]; var k1 = qkv[k_base + 1u]; var k2 = qkv[k_base + 2u]; var k3 = qkv[k_base + 3u];

    // Exact MLX Q/K rms_norm(1e-6) * inv_scale^2 and * inv_scale
    sh_qnorm[tid] = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
    sh_knorm[tid] = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
    workgroupBarrier();
    for (var s = 16u; s > 0u; s >>= 1u) {
      if (tid < s) {
        sh_qnorm[tid] += sh_qnorm[tid + s];
        sh_knorm[tid] += sh_knorm[tid + s];
      }
      workgroupBarrier();
    }
    let q_scale = inv_sqrt_d * inv_sqrt_d * inverseSqrt(sh_qnorm[0] / 128.0 + 1e-6);
    let k_scale = inv_sqrt_d * inverseSqrt(sh_knorm[0] / 128.0 + 1e-6);
    q0 *= q_scale; q1 *= q_scale; q2 *= q_scale; q3 *= q_scale;
    k0 *= k_scale; k1 *= k_scale; k2 *= k_scale; k3 *= k_scale;

    let g_val = exp(neg_exp_a * softplus(a_in[t * 16u + hv] + dt_b));
    let beta_val = sigmoid(b_in[t * 16u + hv]);

    s0 *= g_val; s1 *= g_val; s2 *= g_val; s3 *= g_val;
    sh_red[tid] = s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3;
    workgroupBarrier();
    for (var s = 16u; s > 0u; s >>= 1u) {
      if (tid < s) { sh_red[tid] += sh_red[tid + s]; }
      workgroupBarrier();
    }
    let delta = (v_val - sh_red[0]) * beta_val;

    s0 += k0 * delta; s1 += k1 * delta; s2 += k2 * delta; s3 += k3 * delta;
    sh_red[tid] = s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3;
    workgroupBarrier();
    for (var s = 16u; s > 0u; s >>= 1u) {
      if (tid < s) { sh_red[tid] += sh_red[tid + s]; }
      workgroupBarrier();
    }
    if (tid == 0u) {
      y_out[t * 2048u + hv * 128u + dv] = sh_red[0];
    }
    workgroupBarrier();
  }

  if (p.save_state != 0u) {
    rec_st[st_base + 0u] = s0;
    rec_st[st_base + 1u] = s1;
    rec_st[st_base + 2u] = s2;
    rec_st[st_base + 3u] = s3;
  }
}
`;

// 7. GatedDeltaNet RMSNormGated: out[r, d] = rmsnorm(Y[r, d]) * W[d] * silu(Z[r, d]) (r = T*16, D=128)
const SHADER_GDN_NORM_GATE = WGSL_COMMON + /* wgsl */ `
struct Params { rows: u32, D: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> Y: array<f32>;
@group(0) @binding(2) var<storage, read> Z: array<f32>;
@group(0) @binding(3) var<storage, read> W: array<f32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;

var<workgroup> sh_ss: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let r = wid.x;
  let d = lid.x;
  if (r >= p.rows) { return; }
  let idx = r * p.D + d;
  let v = Y[idx];
  sh_ss[d] = v * v;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (d < s) { sh_ss[d] += sh_ss[d + s]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(sh_ss[0] / f32(p.D) + 1e-6);
  Out[idx] = v * inv * W[d] * silu(Z[idx]);
}
`;

// 8a. Full Attention Q Prep (4 storage buffers): split q_proj[T, 4096] -> Q[T, 8, 256] + Gate[T, 2048], q_norm + partial RoPE
const SHADER_GQA_Q = /* wgsl */ `
struct Params { T: u32, pos_offset: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> qg_raw: array<f32>;
@group(0) @binding(2) var<storage, read> q_norm: array<f32>;
@group(0) @binding(3) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> gate_out: array<f32>;

var<workgroup> sh_ss: array<f32, 256>;
var<workgroup> sh_vec: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = wid.x;
  let h = wid.y; // 0..7
  let d = lid.x; // 0..255
  if (t >= p.T) { return; }

  let pos = f32(p.pos_offset + t);
  let src_q = t * 4096u + h * 512u + d;
  let src_g = t * 4096u + h * 512u + 256u + d;
  let qv = qg_raw[src_q];
  gate_out[t * 2048u + h * 256u + d] = qg_raw[src_g];

  sh_ss[d] = qv * qv;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (d < s) { sh_ss[d] += sh_ss[d + s]; }
    workgroupBarrier();
  }
  let qn = qv * inverseSqrt(sh_ss[0] / 256.0 + 1e-6) * q_norm[d];
  sh_vec[d] = qn;
  workgroupBarrier();

  var final_q = qn;
  if (d < 64u) {
    let half_r = 32u;
    let pair = d % half_r;
    let freq = 1.0 / pow(10000000.0, f32(pair * 2u) / 64.0);
    let ang = pos * freq;
    let c = cos(ang);
    let s = sin(ang);
    let x0 = sh_vec[pair];
    let x1 = sh_vec[pair + half_r];
    final_q = select(x1 * c + x0 * s, x0 * c - x1 * s, d < half_r);
  }
  q_out[(t * 8u + h) * 256u + d] = final_q;
}
`;

// 8b. Full Attention KV Prep (5 storage buffers): k_norm + partial RoPE -> write K/V caches
const SHADER_GQA_KV = /* wgsl */ `
struct Params { T: u32, pos_offset: u32, max_seq: u32, _p0: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> k_raw: array<f32>;
@group(0) @binding(2) var<storage, read> v_raw: array<f32>;
@group(0) @binding(3) var<storage, read> k_norm: array<f32>;
@group(0) @binding(4) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(5) var<storage, read_write> v_cache: array<f32>;

var<workgroup> sh_ss: array<f32, 256>;
var<workgroup> sh_vec: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = wid.x;
  let kh = wid.y; // 0..1
  let d = lid.x;  // 0..255
  if (t >= p.T) { return; }

  let pos = f32(p.pos_offset + t);
  let src_k = t * 512u + kh * 256u + d;
  let kv = k_raw[src_k];
  v_cache[(kh * p.max_seq + (p.pos_offset + t)) * 256u + d] = v_raw[src_k];

  sh_ss[d] = kv * kv;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (d < s) { sh_ss[d] += sh_ss[d + s]; }
    workgroupBarrier();
  }
  let kn = kv * inverseSqrt(sh_ss[0] / 256.0 + 1e-6) * k_norm[d];
  sh_vec[d] = kn;
  workgroupBarrier();

  var final_k = kn;
  if (d < 64u) {
    let half_r = 32u;
    let pair = d % half_r;
    let freq = 1.0 / pow(10000000.0, f32(pair * 2u) / 64.0);
    let ang = pos * freq;
    let c = cos(ang);
    let s = sin(ang);
    let x0 = sh_vec[pair];
    let x1 = sh_vec[pair + half_r];
    final_k = select(x1 * c + x0 * s, x0 * c - x1 * s, d < half_r);
  }
  k_cache[(kh * p.max_seq + (p.pos_offset + t)) * 256u + d] = final_k;
}
`;

// 9. Causal GQA Attention + Output Gate (sigmoid(gate)): online softmax over pos 0..pos_offset+t
const SHADER_GQA_ATTN = WGSL_COMMON + /* wgsl */ `
struct Params { T: u32, pos_offset: u32, max_seq: u32, _p0: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q_in: array<f32>;     // [T, 8, 256]
@group(0) @binding(2) var<storage, read> gate_in: array<f32>;  // [T, 2048]
@group(0) @binding(3) var<storage, read> k_cache: array<f32>;  // [2, max_seq, 256]
@group(0) @binding(4) var<storage, read> v_cache: array<f32>;  // [2, max_seq, 256]
@group(0) @binding(5) var<storage, read_write> out: array<f32>;// [T, 2048]

var<workgroup> sh_dot: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = wid.x;
  let h = wid.y; // 0..7
  let d = lid.x; // 0..255
  if (t >= p.T) { return; }

  let kh = h >> 2u; // 8 Q heads / 2 KV heads = 4
  let q_val = q_in[(t * 8u + h) * 256u + d];
  let seq_len = p.pos_offset + t + 1u;
  let scale = 0.0625; // 1 / sqrt(256)

  var m_max: f32 = -1e30;
  var l_sum: f32 = 0.0;
  var o_acc: f32 = 0.0;

  let kv_head_base = kh * p.max_seq * 256u;
  for (var s = 0u; s < seq_len; s++) {
    let k_val = k_cache[kv_head_base + s * 256u + d];
    sh_dot[d] = q_val * k_val;
    workgroupBarrier();
    for (var r = 128u; r > 0u; r >>= 1u) {
      if (d < r) { sh_dot[d] += sh_dot[d + r]; }
      workgroupBarrier();
    }
    let score = sh_dot[0] * scale;
    let new_m = max(m_max, score);
    let corr = exp(m_max - new_m);
    let w = exp(score - new_m);
    l_sum = l_sum * corr + w;
    o_acc = o_acc * corr + w * v_cache[kv_head_base + s * 256u + d];
    m_max = new_m;
    workgroupBarrier();
  }

  let out_idx = t * 2048u + h * 256u + d;
  out[out_idx] = (o_acc / l_sum) * sigmoid(gate_in[out_idx]);
}
`;

// 10. GPU Parallel Argmax (stage 1: 248,320 -> 970 blocks; stage 2: 970 -> 1 token ID)
const SHADER_ARGMAX_1 = /* wgsl */ `
struct Params { n: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_vals: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_idxs: array<u32>;

var<workgroup> sh_v: array<f32, 256>;
var<workgroup> sh_i: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let idx = wid.x * 256u + tid;
  if (idx < p.n) {
    sh_v[tid] = logits[idx];
    sh_i[tid] = idx;
  } else {
    sh_v[tid] = -1e30;
    sh_i[tid] = 0u;
  }
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      if (sh_v[tid + s] > sh_v[tid]) {
        sh_v[tid] = sh_v[tid + s];
        sh_i[tid] = sh_i[tid + s];
      }
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    out_vals[wid.x] = sh_v[0];
    out_idxs[wid.x] = sh_i[0];
  }
}
`;

const SHADER_ARGMAX_2 = /* wgsl */ `
struct Params { n: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> in_vals: array<f32>;
@group(0) @binding(2) var<storage, read> in_idxs: array<u32>;
@group(0) @binding(3) var<storage, read_write> best_idx: array<u32>;

var<workgroup> sh_v: array<f32, 256>;
var<workgroup> sh_i: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var bv: f32 = -1e30;
  var bi: u32 = 0u;
  for (var i = tid; i < p.n; i += 256u) {
    if (in_vals[i] > bv) {
      bv = in_vals[i];
      bi = in_idxs[i];
    }
  }
  sh_v[tid] = bv;
  sh_i[tid] = bi;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      if (sh_v[tid + s] > sh_v[tid]) {
        sh_v[tid] = sh_v[tid + s];
        sh_i[tid] = sh_i[tid + s];
      }
    }
    workgroupBarrier();
  }
  if (tid == 0u) { best_idx[0] = sh_i[0]; }
}
`;

// ==================== ENGINE CLASS ====================

export class WebGPUQwenEngine {
  constructor(device, weights, adapter) {
    this.device = device;
    this.w = weights;
    this.adapter = adapter;
    this._pendingUniforms = [];
    this._initPipelines();
    this._initScratchBuffers();
  }

  _mkPipeline(code) {
    const mod = this.device.createShaderModule({ code });
    return this.device.createComputePipeline({
      layout: 'auto',
      compute: { module: mod, entryPoint: 'main' },
    });
  }

  _initPipelines() {
    this.pEmbed = this._mkPipeline(SHADER_EMBED);
    this.pMatmul = this._mkPipeline(SHADER_Q4_MATMUL);
    this.pRms = this._mkPipeline(SHADER_RMSNORM);
    this.pElem = this._mkPipeline(SHADER_ELEMWISE);
    this.pGdnConv = this._mkPipeline(SHADER_GDN_CONV);
    this.pGdnRule = this._mkPipeline(SHADER_GDN_RULE);
    this.pGdnNormGate = this._mkPipeline(SHADER_GDN_NORM_GATE);
    this.pGqaQ = this._mkPipeline(SHADER_GQA_Q);
    this.pGqaKV = this._mkPipeline(SHADER_GQA_KV);
    this.pGqaAttn = this._mkPipeline(SHADER_GQA_ATTN);
    this.pArgmax1 = this._mkPipeline(SHADER_ARGMAX_1);
    this.pArgmax2 = this._mkPipeline(SHADER_ARGMAX_2);
  }

  _mkBuf(bytes, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST) {
    return this.device.createBuffer({ size: Math.max(16, (bytes + 3) & ~3), usage });
  }

  _initScratchBuffers() {
    const d = this.device;
    // Uniform ring pool (allocated per dispatch cleanly or via small uniform buffers)
    this.idsBuf = this._mkBuf(MAX_SEQ * 4);
    this.hBuf = this._mkBuf(MAX_SEQ * D_MODEL * 4);
    this.normBuf = this._mkBuf(MAX_SEQ * D_MODEL * 4);
    this.x0NormBuf = this._mkBuf(MAX_SEQ * D_MODEL * 4);
    this.tmpOutBuf = this._mkBuf(MAX_SEQ * D_MODEL * 4);
    this.deltaBuf = this._mkBuf(MAX_SEQ * D_MODEL * 4);

    // MLP scratch
    this.mlpGateBuf = this._mkBuf(MAX_SEQ * INTERMEDIATE * 4);
    this.mlpUpBuf = this._mkBuf(MAX_SEQ * INTERMEDIATE * 4);

    // GDN scratch
    this.gdnQkvRaw = this._mkBuf(MAX_SEQ * GDN_CONV_DIM * 4);
    this.gdnQkvConv = this._mkBuf(MAX_SEQ * GDN_CONV_DIM * 4);
    this.gdnZ = this._mkBuf(MAX_SEQ * 2048 * 4);
    this.gdnA = this._mkBuf(MAX_SEQ * GDN_HEADS * 4);
    this.gdnB = this._mkBuf(MAX_SEQ * GDN_HEADS * 4);
    this.gdnY = this._mkBuf(MAX_SEQ * 2048 * 4);
    this.gdnNormOut = this._mkBuf(MAX_SEQ * 2048 * 4);

    // Full Attention scratch
    this.faQRaw = this._mkBuf(MAX_SEQ * 4096 * 4);
    this.faKRaw = this._mkBuf(MAX_SEQ * 512 * 4);
    this.faVRaw = this._mkBuf(MAX_SEQ * 512 * 4);
    this.faQ = this._mkBuf(MAX_SEQ * 2048 * 4);
    this.faGate = this._mkBuf(MAX_SEQ * 2048 * 4);
    this.faAttnOut = this._mkBuf(MAX_SEQ * 2048 * 4);

    // LM head logits (only for last token, T=1!) + GPU argmax
    this.lastHiddenBuf = this._mkBuf(D_MODEL * 4);
    this.logitsBuf = this._mkBuf(VOCAB_SIZE * 4);
    const nBlocks = Math.ceil(VOCAB_SIZE / 256);
    this.argValsBuf = this._mkBuf(nBlocks * 4);
    this.argIdxsBuf = this._mkBuf(nBlocks * 4);
    this.argBestBuf = this._mkBuf(4);

    // Per-layer transient caches (ONLY used during a single query decode, NEVER carried across chunks!)
    this.layerCaches = this.w.layers.map((l) => {
      if (l.isFull) {
        return {
          kCache: this._mkBuf(FA_KV_HEADS * MAX_SEQ * FA_HEAD_DIM * 4),
          vCache: this._mkBuf(FA_KV_HEADS * MAX_SEQ * FA_HEAD_DIM * 4),
        };
      }
      return {
        convState: this._mkBuf((GDN_CONV_K - 1) * GDN_CONV_DIM * 4),
        recState: this._mkBuf(GDN_HEADS * GDN_DIM * GDN_DIM * 4),
      };
    });

    // Staging readback buffers
    this.readTapStage = d.createBuffer({
      size: MAX_SEQ * D_MODEL * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    this.readX0Stage = d.createBuffer({
      size: MAX_SEQ * D_MODEL * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    this.readTokStage = d.createBuffer({
      size: 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  }

  _mkUniform(u32Vals, f32Overrides = null) {
    const ab = new ArrayBuffer(16);
    const u32 = new Uint32Array(ab);
    for (let i = 0; i < u32Vals.length; i++) u32[i] = u32Vals[i];
    if (f32Overrides) {
      const f32 = new Float32Array(ab);
      for (const [idx, val] of Object.entries(f32Overrides)) f32[Number(idx)] = val;
    }
    const buf = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(buf, 0, ab);
    this._pendingUniforms.push(buf);
    return buf;
  }

  _flushUniforms() {
    if (!this._pendingUniforms.length) return;
    const batch = this._pendingUniforms;
    this._pendingUniforms = [];
    this.device.queue.onSubmittedWorkDone().then(() => {
      for (const b of batch) b.destroy();
    });
  }

  _dispatch(enc, pipeline, entries, gx, gy = 1, gz = 1) {
    const bg = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: entries.map((resource, binding) => ({ binding, resource: { buffer: resource } })),
    });
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(gx, gy, gz);
    pass.end();
  }

  _encodeMatmul(enc, X, q4, Y, T, N, K) {
    const gridX = Math.min(N, 4096);
    const gridY = Math.ceil(N / gridX);
    const u = this._mkUniform([T, N, K, gridX]);
    this._dispatch(enc, this.pMatmul, [u, X, q4.w, q4.s, q4.b, Y], gridX, gridY, T);
  }

  _encodeRms(enc, X, W, Y, rows, D) {
    const u = this._mkUniform([rows, D, 0, 0], { 2: 1e-6 });
    this._dispatch(enc, this.pRms, [u, X, W, Y], rows, 1, 1);
  }

  _encodeElem(enc, A, B, n, mode) {
    const u = this._mkUniform([n, mode, 0, 0]);
    this._dispatch(enc, this.pElem, [u, A, B], Math.ceil(n / 256), 1, 1);
  }

  _encodeLayer(enc, layerIdx, T, posOffset, useCache, saveCache) {
    const l = this.w.layers[layerIdx];
    const cache = this.layerCaches[layerIdx];

    // 1. input_layernorm(h) -> normBuf
    this._encodeRms(enc, this.hBuf, l.inNorm, this.normBuf, T, D_MODEL);

    // 2. Attention / GatedDeltaNet -> tmpOutBuf
    if (l.isFull) {
      this._encodeMatmul(enc, this.normBuf, l.qProj, this.faQRaw, T, 4096, D_MODEL);
      this._encodeMatmul(enc, this.normBuf, l.kProj, this.faKRaw, T, 512, D_MODEL);
      this._encodeMatmul(enc, this.normBuf, l.vProj, this.faVRaw, T, 512, D_MODEL);

      const uQ = this._mkUniform([T, posOffset, 0, 0]);
      this._dispatch(enc, this.pGqaQ, [uQ, this.faQRaw, l.qNorm, this.faQ, this.faGate], T, FA_Q_HEADS, 1);
      const uKV = this._mkUniform([T, posOffset, MAX_SEQ, 0]);
      this._dispatch(enc, this.pGqaKV, [uKV, this.faKRaw, this.faVRaw, l.kNorm, cache.kCache, cache.vCache], T, FA_KV_HEADS, 1);
      const uAttn = this._mkUniform([T, posOffset, MAX_SEQ, 0]);
      this._dispatch(
        enc,
        this.pGqaAttn,
        [uAttn, this.faQ, this.faGate, cache.kCache, cache.vCache, this.faAttnOut],
        T,
        FA_Q_HEADS,
        1
      );
      this._encodeMatmul(enc, this.faAttnOut, l.oProj, this.tmpOutBuf, T, D_MODEL, 2048);
    } else {
      this._encodeMatmul(enc, this.normBuf, l.inQkv, this.gdnQkvRaw, T, GDN_CONV_DIM, D_MODEL);
      this._encodeMatmul(enc, this.normBuf, l.inZ, this.gdnZ, T, 2048, D_MODEL);
      this._encodeMatmul(enc, this.normBuf, l.inA, this.gdnA, T, GDN_HEADS, D_MODEL);
      this._encodeMatmul(enc, this.normBuf, l.inB, this.gdnB, T, GDN_HEADS, D_MODEL);

      const uConv = this._mkUniform([T, GDN_CONV_DIM, useCache ? 1 : 0, saveCache ? 1 : 0]);
      this._dispatch(
        enc,
        this.pGdnConv,
        [uConv, this.gdnQkvRaw, l.conv1dW, cache.convState, this.gdnQkvConv],
        Math.ceil(GDN_CONV_DIM / 128),
        1,
        1
      );

      const uRule = this._mkUniform([T, useCache ? 1 : 0, saveCache ? 1 : 0, 0]);
      this._dispatch(
        enc,
        this.pGdnRule,
        [uRule, this.gdnQkvConv, this.gdnA, this.gdnB, l.aLog, l.dtBias, cache.recState, this.gdnY],
        1,
        GDN_DIM,
        GDN_HEADS
      );

      const uNg = this._mkUniform([T * GDN_HEADS, GDN_DIM, 0, 0]);
      this._dispatch(
        enc,
        this.pGdnNormGate,
        [uNg, this.gdnY, this.gdnZ, l.normW, this.gdnNormOut],
        T * GDN_HEADS,
        1,
        1
      );
      this._encodeMatmul(enc, this.gdnNormOut, l.outProj, this.tmpOutBuf, T, D_MODEL, 2048);
    }

    // Residual add: h += tmpOut
    this._encodeElem(enc, this.tmpOutBuf, this.hBuf, T * D_MODEL, 0);

    // 3. post_attention_layernorm(h) -> normBuf -> SwiGLU MLP -> tmpOutBuf
    this._encodeRms(enc, this.hBuf, l.postNorm, this.normBuf, T, D_MODEL);
    this._encodeMatmul(enc, this.normBuf, l.mlpGate, this.mlpGateBuf, T, INTERMEDIATE, D_MODEL);
    this._encodeMatmul(enc, this.normBuf, l.mlpUp, this.mlpUpBuf, T, INTERMEDIATE, D_MODEL);
    this._encodeElem(enc, this.mlpGateBuf, this.mlpUpBuf, T * INTERMEDIATE, 1); // mlpUp = silu(gate) * up
    this._encodeMatmul(enc, this.mlpUpBuf, l.mlpDown, this.tmpOutBuf, T, D_MODEL, INTERMEDIATE);
    this._encodeElem(enc, this.tmpOutBuf, this.hBuf, T * D_MODEL, 0);
  }

  async _readFloatBuffer(srcBuf, stageBuf, floatCount) {
    const bytes = floatCount * 4;
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(srcBuf, 0, stageBuf, 0, bytes);
    this.device.queue.submit([enc.finish()]);
    await stageBuf.mapAsync(GPUMapMode.READ, 0, bytes);
    const out = new Float32Array(stageBuf.getMappedRange(0, bytes).slice(0));
    stageBuf.unmap();
    return out;
  }

  _addDeltaToGPU(targetBuf, deltaF32) {
    this.device.queue.writeBuffer(this.deltaBuf, 0, deltaF32);
    const enc = this.device.createCommandEncoder();
    this._encodeElem(enc, this.deltaBuf, targetBuf, deltaF32.length, 0);
    this.device.queue.submit([enc.finish()]);
  }

  // ---- Zero-KV Chunk Ingest: prefix early-exit at layer 19 -> updates 16.04 KiB SymState! ----
  async ingestChunk(tokenIds, symState) {
    const T = Math.min(tokenIds.length, MAX_SEQ);
    const idsU32 = new Uint32Array(T);
    for (let i = 0; i < T; i++) idsU32[i] = tokenIds[i];
    this.device.queue.writeBuffer(this.idsBuf, 0, idsU32);

    const enc = this.device.createCommandEncoder();
    // Embed lookup -> hBuf
    const uEmb = this._mkUniform([T, D_MODEL, 0, 0]);
    this._dispatch(
      enc,
      this.pEmbed,
      [uEmb, this.idsBuf, this.w.embed.w, this.w.embed.s, this.w.embed.b, this.hBuf],
      Math.ceil(D_MODEL / 128),
      T,
      1
    );
    // Capture x0_norm = layers[0].input_layernorm(embed)
    this._encodeRms(enc, this.hBuf, this.w.layers[0].inNorm, this.x0NormBuf, T, D_MODEL);

    // Run ONLY layers 0..18 (Zero-KV, no cache saved, early-exit skipping layers 19..23 + lm_head!)
    for (let l = 0; l < TAP_LAYER; l++) {
      this._encodeLayer(enc, l, T, 0, false, false);
    }
    // Capture x_tap = layers[19].input_layernorm(h19)
    this._encodeRms(enc, this.hBuf, this.w.layers[TAP_LAYER].inNorm, this.normBuf, T, D_MODEL);

    // Copy both tapped tensors to staging buffers in the same submit!
    const bytes = T * D_MODEL * 4;
    enc.copyBufferToBuffer(this.x0NormBuf, 0, this.readX0Stage, 0, bytes);
    enc.copyBufferToBuffer(this.normBuf, 0, this.readTapStage, 0, bytes);
    this.device.queue.submit([enc.finish()]);
    this._flushUniforms();

    await Promise.all([
      this.readX0Stage.mapAsync(GPUMapMode.READ, 0, bytes),
      this.readTapStage.mapAsync(GPUMapMode.READ, 0, bytes),
    ]);
    const x0Raw = new Float32Array(this.readX0Stage.getMappedRange(0, bytes).slice(0));
    const xTapRaw = new Float32Array(this.readTapStage.getMappedRange(0, bytes).slice(0));
    this.readX0Stage.unmap();
    this.readTapStage.unmap();

    const x0Scaled = unitL2ScaleSeq(x0Raw, T, D_MODEL);
    const xTapScaled = unitL2ScaleSeq(xTapRaw, T, D_MODEL);
    return this.adapter.updateState(symState, x0Scaled, xTapScaled, T);
  }

  // ---- Query Prefill + Streaming Autoregressive Decode (with or without RegisterLoRA readback!) ----
  async generate(promptIds, symState, { useAdapter = true, maxTokens = 48, stopIds = new Set([248046, 248044]), stopOnCloseBrace = true, tokenizer = null, onToken = null } = {}) {
    const T0 = Math.min(promptIds.length, MAX_SEQ - maxTokens - 2);
    const idsU32 = new Uint32Array(T0);
    for (let i = 0; i < T0; i++) idsU32[i] = promptIds[i];
    this.device.queue.writeBuffer(this.idsBuf, 0, idsU32);

    // 1. Prefix layers 0..18 (saving transient cache for THIS query's autoregressive decode only)
    let enc = this.device.createCommandEncoder();
    const uEmb = this._mkUniform([T0, D_MODEL, 0, 0]);
    this._dispatch(
      enc,
      this.pEmbed,
      [uEmb, this.idsBuf, this.w.embed.w, this.w.embed.s, this.w.embed.b, this.hBuf],
      Math.ceil(D_MODEL / 128),
      T0,
      1
    );
    if (useAdapter) {
      this._encodeRms(enc, this.hBuf, this.w.layers[0].inNorm, this.x0NormBuf, T0, D_MODEL);
    }
    for (let l = 0; l < TAP_LAYER; l++) {
      this._encodeLayer(enc, l, T0, 0, false, true);
    }

    let z19 = null;
    let z22 = null;
    let queryDebug = null;

    if (useAdapter) {
      this._encodeRms(enc, this.hBuf, this.w.layers[TAP_LAYER].inNorm, this.normBuf, T0, D_MODEL);
      const bytes = T0 * D_MODEL * 4;
      enc.copyBufferToBuffer(this.x0NormBuf, 0, this.readX0Stage, 0, bytes);
      enc.copyBufferToBuffer(this.normBuf, 0, this.readTapStage, 0, bytes);
      this.device.queue.submit([enc.finish()]);

      await Promise.all([
        this.readX0Stage.mapAsync(GPUMapMode.READ, 0, bytes),
        this.readTapStage.mapAsync(GPUMapMode.READ, 0, bytes),
      ]);
      const x0Raw = new Float32Array(this.readX0Stage.getMappedRange(0, bytes).slice(0));
      const xTapRaw = new Float32Array(this.readTapStage.getMappedRange(0, bytes).slice(0));
      this.readX0Stage.unmap();
      this.readTapStage.unmap();

      const x0Scaled = unitL2ScaleSeq(x0Raw, T0, D_MODEL);
      const xTapScaled = unitL2ScaleSeq(xTapRaw, T0, D_MODEL);
      const qRes = this.adapter.buildQueryZMem(symState, x0Scaled, xTapScaled, T0);
      queryDebug = qRes;
      const zPrepared = this.adapter.prepareReadbackZ(qRes.zMem);
      z19 = zPrepared.z19;
      z22 = zPrepared.z22;

      // Inject L19 readback: h19 += readbackL19(z19, h19)
      const h19 = await this._readFloatBuffer(this.hBuf, this.readTapStage, T0 * D_MODEL);
      const d19 = this.adapter.readbackL19(z19, h19, T0);
      this._addDeltaToGPU(this.hBuf, d19);

      // Run layers 19, 20, 21
      enc = this.device.createCommandEncoder();
      for (let l = TAP_LAYER; l < 22; l++) {
        this._encodeLayer(enc, l, T0, 0, false, true);
      }
      this.device.queue.submit([enc.finish()]);

      // Inject L22 readback: h22 += readbackL22(z22, h22)
      const h22 = await this._readFloatBuffer(this.hBuf, this.readTapStage, T0 * D_MODEL);
      const d22 = this.adapter.readbackL22(z22, h22, T0);
      this._addDeltaToGPU(this.hBuf, d22);

      // Run layers 22, 23 + finalNorm
      enc = this.device.createCommandEncoder();
      for (let l = 22; l < NUM_LAYERS; l++) {
        this._encodeLayer(enc, l, T0, 0, false, true);
      }
      this._encodeRms(enc, this.hBuf, this.w.finalNorm, this.normBuf, T0, D_MODEL);
      // Extract only last token [1, 1024] for final readback + lm_head!
      enc.copyBufferToBuffer(this.normBuf, (T0 - 1) * D_MODEL * 4, this.lastHiddenBuf, 0, D_MODEL * 4);
      this.device.queue.submit([enc.finish()]);

      const xLast = await this._readFloatBuffer(this.lastHiddenBuf, this.readTapStage, D_MODEL);
      const dFinal = this.adapter.readbackFinal(z22, xLast, 1);
      this._addDeltaToGPU(this.lastHiddenBuf, dFinal);
    } else {
      for (let l = TAP_LAYER; l < NUM_LAYERS; l++) {
        this._encodeLayer(enc, l, T0, 0, false, true);
      }
      this._encodeRms(enc, this.hBuf, this.w.finalNorm, this.normBuf, T0, D_MODEL);
      enc.copyBufferToBuffer(this.normBuf, (T0 - 1) * D_MODEL * 4, this.lastHiddenBuf, 0, D_MODEL * 4);
      this.device.queue.submit([enc.finish()]);
    }

    // LM Head + GPU Argmax -> next token
    let nextTok = await this._lmHeadArgmax();
    const outIds = [];
    let pos = T0;

    for (let step = 0; step < maxTokens; step++) {
      if (stopIds.has(nextTok)) break;
      outIds.push(nextTok);
      const piece = tokenizer ? tokenizer.decode([nextTok]) : '';
      if (onToken) onToken(piece, outIds);
      if (stopOnCloseBrace && piece.includes('}')) break;
      if (step + 1 === maxTokens) break;

      // Single-token decode step (T = 1)
      this.device.queue.writeBuffer(this.idsBuf, 0, new Uint32Array([nextTok]));
      enc = this.device.createCommandEncoder();
      const uE1 = this._mkUniform([1, D_MODEL, 0, 0]);
      this._dispatch(
        enc,
        this.pEmbed,
        [uE1, this.idsBuf, this.w.embed.w, this.w.embed.s, this.w.embed.b, this.hBuf],
        Math.ceil(D_MODEL / 128),
        1,
        1
      );
      for (let l = 0; l < TAP_LAYER; l++) {
        this._encodeLayer(enc, l, 1, pos, true, true);
      }

      if (useAdapter) {
        this.device.queue.submit([enc.finish()]);
        const h19 = await this._readFloatBuffer(this.hBuf, this.readTapStage, D_MODEL);
        const d19 = this.adapter.readbackL19(z19, h19, 1);
        this._addDeltaToGPU(this.hBuf, d19);

        enc = this.device.createCommandEncoder();
        for (let l = TAP_LAYER; l < 22; l++) {
          this._encodeLayer(enc, l, 1, pos, true, true);
        }
        this.device.queue.submit([enc.finish()]);
        const h22 = await this._readFloatBuffer(this.hBuf, this.readTapStage, D_MODEL);
        const d22 = this.adapter.readbackL22(z22, h22, 1);
        this._addDeltaToGPU(this.hBuf, d22);

        enc = this.device.createCommandEncoder();
        for (let l = 22; l < NUM_LAYERS; l++) {
          this._encodeLayer(enc, l, 1, pos, true, true);
        }
        this._encodeRms(enc, this.hBuf, this.w.finalNorm, this.lastHiddenBuf, 1, D_MODEL);
        this.device.queue.submit([enc.finish()]);

        const xLast = await this._readFloatBuffer(this.lastHiddenBuf, this.readTapStage, D_MODEL);
        const dFinal = this.adapter.readbackFinal(z22, xLast, 1);
        this._addDeltaToGPU(this.lastHiddenBuf, dFinal);
      } else {
        for (let l = TAP_LAYER; l < NUM_LAYERS; l++) {
          this._encodeLayer(enc, l, 1, pos, true, true);
        }
        this._encodeRms(enc, this.hBuf, this.w.finalNorm, this.lastHiddenBuf, 1, D_MODEL);
        this.device.queue.submit([enc.finish()]);
      }

      nextTok = await this._lmHeadArgmax();
      pos += 1;
    }

    const text = tokenizer ? tokenizer.decode(outIds) : '';
    return { text, outIds, queryDebug };
  }

  async _lmHeadArgmax() {
    const enc = this.device.createCommandEncoder();
    // Tied lm_head: logits[1, 248320] = lastHidden[1, 1024] @ embed_tokens^T
    this._encodeMatmul(enc, this.lastHiddenBuf, this.w.embed, this.logitsBuf, 1, VOCAB_SIZE, D_MODEL);
    const nBlocks = Math.ceil(VOCAB_SIZE / 256);
    const u1 = this._mkUniform([VOCAB_SIZE, 0, 0, 0]);
    this._dispatch(enc, this.pArgmax1, [u1, this.logitsBuf, this.argValsBuf, this.argIdxsBuf], nBlocks, 1, 1);
    const u2 = this._mkUniform([nBlocks, 0, 0, 0]);
    this._dispatch(enc, this.pArgmax2, [u2, this.argValsBuf, this.argIdxsBuf, this.argBestBuf], 1, 1, 1);
    enc.copyBufferToBuffer(this.argBestBuf, 0, this.readTokStage, 0, 4);
    this.device.queue.submit([enc.finish()]);
    this._flushUniforms();

    await this.readTokStage.mapAsync(GPUMapMode.READ, 0, 4);
    const tokId = new Uint32Array(this.readTokStage.getMappedRange(0, 4))[0];
    this.readTokStage.unmap();
    return tokId;
  }
}
