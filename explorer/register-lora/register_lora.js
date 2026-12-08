// Exact float32 port of RegisterLoRA v4/v4.1 (`register_lora/torch_engine.py`)
// Zero-base-mutation 16.04 KiB (16,428 B) Dual-Bank Working Memory Sidecar + Safetensors I/O

const D_MODEL = 1024;
const D_BOT = 24;
const N_SALIENT = 2;
const ATTN_HIDDEN = 16;
const D_SEM = (3 + N_SALIENT) * D_BOT; // 120
const N_HEADS = 4;
const D_K = 256;
const D_K_LIN = 128;
const D_K_RFF = 64;
const D_V = 4;
const KEY_ATTN_HIDDEN = 24;
const KEY_DELTA_RANK = 8;
const CTRL_HIDDEN = 64;
const N_LIN = 8;
const N_PHASE = 2;
const N_CH = N_LIN + N_PHASE; // 10
const ALU_HIDDEN = 48;
const ALU_OUT_DIM = 20;
const D_MEM = ALU_OUT_DIM + N_HEADS * D_V + 4 * N_HEADS; // 52
const SLOT_HIDDEN = 56;
const RB_MID_HIDDEN = 20;
const RB_FINAL_HIDDEN = 43;
const RB_MID_SCALE = 0.25;
const RB_FINAL_SCALE = 3.0;
const SQRT_D_MODEL = Math.sqrt(D_MODEL);
const LIN_ORTH_SCALE = Math.sqrt(D_MODEL / D_K_LIN);

const USE_SPAN = new Float32Array([0.0, 0.0, 1.0, 1.0]);
const BIND_W = new Float32Array([0.0, 0.0, 1.2, 1.6]);

// IEEE-754 float16 -> float32 helper for loading qr_projections_f16.bin
function fp16ToF32Array(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i];
    const s = (h >> 15) & 1;
    const e = (h >> 10) & 0x1f;
    const m = h & 0x3ff;
    let val;
    if (e === 0) {
      val = (m / 1024) * Math.pow(2, -14);
    } else if (e === 31) {
      val = m === 0 ? Infinity : NaN;
    } else {
      val = (1 + m / 1024) * Math.pow(2, e - 15);
    }
    out[i] = s ? -val : val;
  }
  return out;
}

export function parseSafetensorsF32(arrayBuffer) {
  const view = new DataView(arrayBuffer);
  const headerLen = Number(view.getBigUint64(0, true));
  const headerBytes = new Uint8Array(arrayBuffer, 8, headerLen);
  const header = JSON.parse(new TextDecoder('utf-8').decode(headerBytes));
  const base = 8 + headerLen;
  const tensors = {};
  for (const [k, info] of Object.entries(header)) {
    if (k === '__metadata__') continue;
    const [start, end] = info.data_offsets;
    const byteLen = end - start;
    if (info.dtype === 'F32') {
      // Copy to aligned buffer
      const slice = arrayBuffer.slice(base + start, base + end);
      tensors[k] = new Float32Array(slice);
    } else if (info.dtype === 'F16') {
      const slice = arrayBuffer.slice(base + start, base + end);
      tensors[k] = fp16ToF32Array(new Uint16Array(slice));
    } else if (info.dtype === 'BF16') {
      const u16 = new Uint16Array(arrayBuffer.slice(base + start, base + end));
      const u32 = new Uint32Array(u16.length);
      for (let i = 0; i < u16.length; i++) u32[i] = u16[i] << 16;
      tensors[k] = new Float32Array(u32.buffer);
    } else {
      tensors[k] = new Uint8Array(arrayBuffer, base + start, byteLen);
    }
  }
  return { tensors, metadata: header.__metadata__ || {} };
}

export function encodeSafetensorsSymState(symState) {
  // Exact 1:1 portable format compatible with `SymState.load` in Python MLX & PyTorch
  const mBytes = new Uint8Array(symState.M.buffer, symState.M.byteOffset, symState.M.byteLength);
  const hBytes = new Uint8Array(symState.hAlu.buffer, symState.hAlu.byteOffset, symState.hAlu.byteLength);
  const nArr = new Float32Array([symState.nChunks]);
  const nBytes = new Uint8Array(nArr.buffer);

  const off0 = 0;
  const off1 = off0 + mBytes.byteLength;
  const off2 = off1 + hBytes.byteLength;
  const off3 = off2 + nBytes.byteLength;

  const headerObj = {
    __metadata__: {
      format: 'register_lora_sym_state_v1',
      runtime: 'webgpu_js',
      state_nbytes: String(off3),
    },
    M: { dtype: 'F32', shape: [1, N_HEADS, D_V, D_K], data_offsets: [off0, off1] },
    h_alu: { dtype: 'F32', shape: [1, 1, N_CH], data_offsets: [off1, off2] },
    n_chunks: { dtype: 'F32', shape: [1, 1], data_offsets: [off2, off3] },
  };
  let headerStr = JSON.stringify(headerObj);
  while (new TextEncoder().encode(headerStr).byteLength % 8 !== 0) headerStr += ' ';
  const headerBytes = new TextEncoder().encode(headerStr);

  const total = 8 + headerBytes.byteLength + off3;
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  dv.setBigUint64(0, BigInt(headerBytes.byteLength), true);
  out.set(headerBytes, 8);
  const base = 8 + headerBytes.byteLength;
  out.set(mBytes, base + off0);
  out.set(hBytes, base + off1);
  out.set(nBytes, base + off2);
  return out;
}

export class SymState {
  constructor(M = null, hAlu = null, nChunks = 0) {
    this.M = M ? new Float32Array(M) : new Float32Array(N_HEADS * D_V * D_K); // 16,384 B
    this.hAlu = hAlu ? new Float32Array(hAlu) : new Float32Array(N_CH); // 40 B
    this.nChunks = nChunks; // 4 B -> total 16,428 B = 16.04 KiB
  }

  clone() {
    return new SymState(this.M, this.hAlu, this.nChunks);
  }

  static fromSafetensors(arrayBuffer) {
    const { tensors } = parseSafetensorsF32(arrayBuffer);
    if (!tensors.M || !tensors.h_alu) throw new Error('Invalid SymState safetensors file');
    const n = tensors.n_chunks ? tensors.n_chunks[0] : 0;
    return new SymState(tensors.M, tensors.h_alu, n);
  }

  headOccupancies() {
    const occ = new Float32Array(N_HEADS);
    const stride = D_V * D_K;
    for (let h = 0; h < N_HEADS; h++) {
      let s = 0;
      const base = h * stride;
      for (let i = 0; i < stride; i++) {
        const v = this.M[base + i];
        s += v * v;
      }
      occ[h] = s;
    }
    return occ;
  }

  totalOccupancy() {
    const occ = this.headOccupancies();
    return occ[0] + occ[1] + occ[2] + occ[3];
  }

  get nbytes() {
    return (N_HEADS * D_V * D_K + N_CH + 1) * 4; // 16,428 B
  }
}

// ---------- Low-level float32 ops ----------

function sigmoid(x) {
  return 1.0 / (1.0 + Math.exp(-x));
}

function silu(x) {
  return x / (1.0 + Math.exp(-x));
}

function stretchedSigmoidSte(z, stretch = 1.15) {
  const margin = 0.5 * (stretch - 1.0);
  const s = sigmoid(z);
  return Math.max(0.0, Math.min(1.0, stretch * s - margin));
}

// out[outDim] = W[outDim, inDim] @ x[inDim] + bias[outDim]
function linearVec(x, W, b, outDim, inDim, out = null) {
  const y = out || new Float32Array(outDim);
  for (let o = 0; o < outDim; o++) {
    let acc = b ? b[o] : 0.0;
    const row = o * inDim;
    for (let i = 0; i < inDim; i++) acc += W[row + i] * x[i];
    y[o] = acc;
  }
  return y;
}

// out[T, outDim] = X[T, inDim] @ W[outDim, inDim]^T + b
function linearSeq(X, T, W, b, outDim, inDim) {
  const Y = new Float32Array(T * outDim);
  for (let t = 0; t < T; t++) {
    const xBase = t * inDim;
    const yBase = t * outDim;
    for (let o = 0; o < outDim; o++) {
      let acc = b ? b[o] : 0.0;
      const wBase = o * inDim;
      for (let i = 0; i < inDim; i++) acc += W[wBase + i] * X[xBase + i];
      Y[yBase + o] = acc;
    }
  }
  return Y;
}

function layerNormInPlace(x, w, b, dim, eps = 1e-5) {
  let mean = 0;
  for (let i = 0; i < dim; i++) mean += x[i];
  mean /= dim;
  let v = 0;
  for (let i = 0; i < dim; i++) {
    const d = x[i] - mean;
    v += d * d;
  }
  const inv = 1.0 / Math.sqrt(v / dim + eps);
  for (let i = 0; i < dim; i++) {
    x[i] = (x[i] - mean) * inv * w[i] + b[i];
  }
  return x;
}

export function unitL2ScaleSeq(xNorm, T, dim = D_MODEL) {
  const out = new Float32Array(T * dim);
  for (let t = 0; t < T; t++) {
    const base = t * dim;
    let ss = 0;
    for (let i = 0; i < dim; i++) {
      const v = xNorm[base + i];
      ss += v * v;
    }
    const inv = 1.0 / Math.max(Math.sqrt(ss + 1e-6), 1e-4);
    for (let i = 0; i < dim; i++) out[base + i] = xNorm[base + i] * inv;
  }
  return out;
}

export class RegisterLoRAAdapter {
  constructor(tensors, qrF16Buffer) {
    this.t = tensors;
    // Load deterministic QR projections [4, 128, 1024] and [4, 64, 1024]
    const qrU16 = new Uint16Array(qrF16Buffer);
    const linCount = N_HEADS * D_K_LIN * D_MODEL;
    const rffCount = N_HEADS * D_K_RFF * D_MODEL;
    this.pOrthLin = fp16ToF32Array(qrU16.subarray(0, linCount));
    this.pOrthRff = fp16ToF32Array(qrU16.subarray(linCount, linCount + rffCount));
  }

  static async load(ckptUrl, qrUrl) {
    const [ckptBuf, qrBuf] = await Promise.all([
      fetch(ckptUrl).then((r) => {
        if (!r.ok) throw new Error(`Failed to fetch adapter: ${r.status}`);
        return r.arrayBuffer();
      }),
      fetch(qrUrl).then((r) => {
        if (!r.ok) throw new Error(`Failed to fetch QR projections: ${r.status}`);
        return r.arrayBuffer();
      }),
    ]);
    const { tensors, metadata } = parseSafetensorsF32(ckptBuf);
    const adapter = new RegisterLoRAAdapter(tensors, qrBuf);
    adapter.metadata = metadata;
    return adapter;
  }

  // ---- ChunkSemanticPooler ----
  _semPool(xTapScaled, T) {
    const t = this.t;
    const uTok = linearSeq(xTapScaled, T, t['sem_pooler.tap.weight'], null, D_BOT, D_MODEL);

    const uMean = new Float32Array(D_BOT);
    const uMax = new Float32Array(D_BOT).fill(-1e30);
    const uMin = new Float32Array(D_BOT).fill(1e30);
    for (let i = 0; i < T; i++) {
      const base = i * D_BOT;
      for (let d = 0; d < D_BOT; d++) {
        const v = uTok[base + d];
        uMean[d] += v;
        if (v > uMax[d]) uMax[d] = v;
        if (v < uMin[d]) uMin[d] = v;
      }
    }
    for (let d = 0; d < D_BOT; d++) uMean[d] /= T;

    // Salient attention
    const salH = linearSeq(
      xTapScaled,
      T,
      t['sem_pooler.sem_attn_in.weight'],
      t['sem_pooler.sem_attn_in.bias'],
      ATTN_HIDDEN,
      D_MODEL
    );
    for (let i = 0; i < T; i++) {
      const row = salH.subarray(i * ATTN_HIDDEN, (i + 1) * ATTN_HIDDEN);
      for (let j = 0; j < ATTN_HIDDEN; j++) row[j] = silu(row[j]);
      layerNormInPlace(row, t['sem_pooler.sem_attn_ln.weight'], t['sem_pooler.sem_attn_ln.bias'], ATTN_HIDDEN);
    }
    const salOut = linearSeq(
      salH,
      T,
      t['sem_pooler.sem_attn_out.weight'],
      t['sem_pooler.sem_attn_out.bias'],
      N_SALIENT,
      ATTN_HIDDEN
    );
    const uSal0 = new Float32Array(D_BOT);
    const uSal1 = new Float32Array(D_BOT);
    for (let s = 0; s < N_SALIENT; s++) {
      const logits = new Float32Array(T);
      let mx = -1e30;
      for (let i = 0; i < T; i++) {
        const v = 8.0 * Math.tanh((4.0 * salOut[i * N_SALIENT + s]) / 8.0);
        logits[i] = v;
        if (v > mx) mx = v;
      }
      let sum = 0;
      for (let i = 0; i < T; i++) {
        logits[i] = Math.exp(logits[i] - mx);
        sum += logits[i];
      }
      const dst = s === 0 ? uSal0 : uSal1;
      for (let i = 0; i < T; i++) {
        const w = logits[i] / sum;
        const base = i * D_BOT;
        for (let d = 0; d < D_BOT; d++) dst[d] += w * uTok[base + d];
      }
    }

    layerNormInPlace(uMean, t['sem_pooler.ln_mean.weight'], t['sem_pooler.ln_mean.bias'], D_BOT);
    layerNormInPlace(uMax, t['sem_pooler.ln_max.weight'], t['sem_pooler.ln_max.bias'], D_BOT);
    layerNormInPlace(uMin, t['sem_pooler.ln_min.weight'], t['sem_pooler.ln_min.bias'], D_BOT);
    layerNormInPlace(uSal0, t['sem_pooler.ln_sal0.weight'], t['sem_pooler.ln_sal0.bias'], D_BOT);
    layerNormInPlace(uSal1, t['sem_pooler.ln_sal1.weight'], t['sem_pooler.ln_sal1.bias'], D_BOT);

    const uSem = new Float32Array(D_SEM);
    uSem.set(uMean, 0);
    uSem.set(uMax, D_BOT);
    uSem.set(uMin, 2 * D_BOT);
    uSem.set(uSal0, 3 * D_BOT);
    uSem.set(uSal1, 4 * D_BOT);
    return uSem;
  }

  // ---- AssocDeltaMemory.extract_key ----
  _extractKey(xL0Scaled, xTapScaled, T) {
    const t = this.t;
    const attH = linearSeq(
      xTapScaled,
      T,
      t['assoc_mem.key_attn_in.weight'],
      t['assoc_mem.key_attn_in.bias'],
      KEY_ATTN_HIDDEN,
      D_MODEL
    );
    for (let i = 0; i < T; i++) {
      const row = attH.subarray(i * KEY_ATTN_HIDDEN, (i + 1) * KEY_ATTN_HIDDEN);
      for (let j = 0; j < KEY_ATTN_HIDDEN; j++) row[j] = silu(row[j]);
      layerNormInPlace(row, t['assoc_mem.key_attn_ln.weight'], t['assoc_mem.key_attn_ln.bias'], KEY_ATTN_HIDDEN);
    }
    const attOut = linearSeq(
      attH,
      T,
      t['assoc_mem.key_attn_out.weight'],
      t['assoc_mem.key_attn_out.bias'],
      N_HEADS,
      KEY_ATTN_HIDDEN
    );

    // alpha[H, T]
    const alpha = new Float32Array(N_HEADS * T);
    for (let h = 0; h < N_HEADS; h++) {
      let mx = -1e30;
      for (let i = 0; i < T; i++) {
        const v = 8.0 * Math.tanh((4.0 * attOut[i * N_HEADS + h]) / 8.0);
        alpha[h * T + i] = v;
        if (v > mx) mx = v;
      }
      let sum = 0;
      for (let i = 0; i < T; i++) {
        const e = Math.exp(alpha[h * T + i] - mx);
        alpha[h * T + i] = e;
        sum += e;
      }
      for (let i = 0; i < T; i++) alpha[h * T + i] /= sum;
    }

    // Multi-lag span binding + QR + Bochner RFF per head -> k[H, D_K]
    const kOut = new Float32Array(N_HEADS * D_K);
    const kDeltaDownW = t['assoc_mem.k_delta_down.weight']; // [8, 1024]
    const kDeltaHead = t['assoc_mem.k_delta_head']; // [4, 8]
    const kDeltaUpW = t['assoc_mem.k_delta_up.weight']; // [128, 8]
    const logGamma = t['assoc_mem.log_gamma']; // [4]
    const rffLogit = t['assoc_mem.rff_logit']; // [4]

    const eComb = new Float32Array(D_MODEL);
    const wFlat = new Float32Array(T);
    const wMix = new Float32Array(T);
    const kLin = new Float32Array(D_K_LIN);
    const kRff = new Float32Array(2 * D_K_RFF);

    for (let h = 0; h < N_HEADS; h++) {
      const aBase = h * T;
      eComb.fill(0);

      if (USE_SPAN[h] === 0.0) {
        // Pure smooth unigram head
        for (let i = 0; i < T; i++) {
          const w = alpha[aBase + i];
          const xBase = i * D_MODEL;
          for (let d = 0; d < D_MODEL; d++) eComb[d] += w * xL0Scaled[xBase + d];
        }
      } else {
        // Span-binding head: e_flat_uni + bind_w * (0.9*lag1 + 0.7*lag2 + 0.55*lag3)
        let aMax = 0;
        for (let i = 0; i < T; i++) if (alpha[aBase + i] > aMax) aMax = alpha[aBase + i];
        let wfSum = 0;
        for (let i = 0; i < T; i++) {
          const wf = Math.tanh((3.0 * alpha[aBase + i]) / (aMax + 1e-6));
          wFlat[i] = wf;
          wfSum += wf;
        }
        const wfDen = Math.max(wfSum, 1e-6);
        for (let i = 0; i < T; i++) {
          wMix[i] = 0.25 * alpha[aBase + i] + 0.75 * (wFlat[i] / wfDen);
        }
        for (let i = 0; i < T; i++) {
          const w = wMix[i];
          const xBase = i * D_MODEL;
          for (let d = 0; d < D_MODEL; d++) eComb[d] += w * xL0Scaled[xBase + d];
        }
        const bw = BIND_W[h] * SQRT_D_MODEL;
        const lags = [
          [1, 37, 0.9],
          [2, 113, 0.7],
          [3, 251, 0.55],
        ];
        for (const [lag, shift, coeff] of lags) {
          if (T <= lag) continue;
          const sc = bw * coeff;
          for (let i = 0; i < T - lag; i++) {
            const mw = sc * wMix[i] * wFlat[i + lag];
            if (mw < 1e-7) continue;
            const x0 = i * D_MODEL;
            const x1 = (i + lag) * D_MODEL;
            for (let d = 0; d < D_MODEL; d++) {
              // torch.roll(x, shifts=shift, dims=-1): out[d] = in[(d - shift + D) % D]
              const src = (d - shift + D_MODEL) & (D_MODEL - 1);
              eComb[d] += mw * xL0Scaled[x0 + d] * xL0Scaled[x1 + src];
            }
          }
        }
      }

      // Unit-L2 normalize eComb
      let eNorm = 0;
      for (let d = 0; d < D_MODEL; d++) eNorm += eComb[d] * eComb[d];
      const eInv = 1.0 / Math.max(Math.sqrt(eNorm + 1e-8), 1e-6);
      for (let d = 0; d < D_MODEL; d++) eComb[d] *= eInv;

      // z_delta = k_delta_up(k_delta_down(e_unit) * k_delta_head[h])
      const kd = linearVec(eComb, kDeltaDownW, null, KEY_DELTA_RANK, D_MODEL);
      for (let r = 0; r < KEY_DELTA_RANK; r++) kd[r] *= kDeltaHead[h * KEY_DELTA_RANK + r];
      const zDelta = linearVec(kd, kDeltaUpW, null, D_K_LIN, KEY_DELTA_RANK);

      // k_lin = norm(p_orth_lin[h] @ e_unit * sqrt(D/D_k_lin) + z_delta)
      const pLinBase = h * D_K_LIN * D_MODEL;
      let linSS = 0;
      for (let j = 0; j < D_K_LIN; j++) {
        let acc = 0;
        const row = pLinBase + j * D_MODEL;
        for (let d = 0; d < D_MODEL; d++) acc += this.pOrthLin[row + d] * eComb[d];
        const v = acc * LIN_ORTH_SCALE + zDelta[j];
        kLin[j] = v;
        linSS += v * v;
      }
      const linInv = 1.0 / Math.max(Math.sqrt(linSS + 1e-8), 1e-6);

      // k_rff = norm([cos(z_rff), sin(z_rff)])
      const gamma = Math.max(0.5, Math.min(8.0, Math.exp(logGamma[h])));
      const rffScale = SQRT_D_MODEL * gamma;
      const pRffBase = h * D_K_RFF * D_MODEL;
      let rffSS = 0;
      for (let j = 0; j < D_K_RFF; j++) {
        let acc = 0;
        const row = pRffBase + j * D_MODEL;
        for (let d = 0; d < D_MODEL; d++) acc += this.pOrthRff[row + d] * eComb[d];
        const z = acc * rffScale;
        const c = Math.cos(z);
        const s = Math.sin(z);
        kRff[j] = c;
        kRff[D_K_RFF + j] = s;
        rffSS += c * c + s * s;
      }
      const rffInv = 1.0 / Math.max(Math.sqrt(rffSS + 1e-8), 1e-6);

      const wRff = sigmoid(rffLogit[h]);
      const wLinS = Math.sqrt(Math.max(1.0 - wRff, 1e-4));
      const wRffS = Math.sqrt(Math.max(wRff, 1e-4));

      const dst = h * D_K;
      let kSS = 0;
      for (let j = 0; j < D_K_LIN; j++) {
        const v = wLinS * (kLin[j] * linInv);
        kOut[dst + j] = v;
        kSS += v * v;
      }
      for (let j = 0; j < 2 * D_K_RFF; j++) {
        const v = wRffS * (kRff[j] * rffInv);
        kOut[dst + D_K_LIN + j] = v;
        kSS += v * v;
      }
      const kInv = 1.0 / Math.max(Math.sqrt(kSS + 1e-8), 1e-6);
      for (let j = 0; j < D_K; j++) kOut[dst + j] *= kInv;
    }

    return { k: kOut, alpha };
  }

  // ---- AssocDeltaMemory.read ----
  _assocRead(M, k) {
    const vProbe = this.t['assoc_mem.v_probe']; // [4, 4]
    const r = new Float32Array(N_HEADS * D_V);
    const rNorm = new Float32Array(N_HEADS);
    const rProbe = new Float32Array(N_HEADS);
    for (let h = 0; h < N_HEADS; h++) {
      let ss = 0;
      let pr = 0;
      const mHead = h * D_V * D_K;
      const kBase = h * D_K;
      for (let v = 0; v < D_V; v++) {
        let acc = 0;
        const mRow = mHead + v * D_K;
        for (let j = 0; j < D_K; j++) acc += M[mRow + j] * k[kBase + j];
        r[h * D_V + v] = acc;
        ss += acc * acc;
        pr += acc * vProbe[h * D_V + v];
      }
      rNorm[h] = Math.max(0.0, Math.sqrt(ss + 1e-4) - 1e-2);
      rProbe[h] = pr;
    }
    return { r, rNorm, rProbe };
  }

  // ---- Update 16.04 KiB SymState from tapped prefix features ----
  updateState(symState, xL0Scaled, xTapScaled, T) {
    const t = this.t;
    const next = symState.clone();
    const uSem = this._semPool(xTapScaled, T);
    const { k, alpha } = this._extractKey(xL0Scaled, xTapScaled, T);
    const { r: rPre, rNorm, rProbe } = this._assocRead(next.M, k);

    // Controller input: [u_sem (120), r_pre (16), r_norm (4), r_probe (4)] = 144
    const ctrlIn = new Float32Array(D_SEM + N_HEADS * D_V + 2 * N_HEADS);
    ctrlIn.set(uSem, 0);
    ctrlIn.set(rPre, D_SEM);
    ctrlIn.set(rNorm, D_SEM + N_HEADS * D_V);
    ctrlIn.set(rProbe, D_SEM + N_HEADS * D_V + N_HEADS);

    const hc = linearVec(ctrlIn, t['assoc_mem.ctrl_in.weight'], t['assoc_mem.ctrl_in.bias'], CTRL_HIDDEN, ctrlIn.length);
    for (let i = 0; i < CTRL_HIDDEN; i++) hc[i] = silu(hc[i]);
    layerNormInPlace(hc, t['assoc_mem.ctrl_ln.weight'], t['assoc_mem.ctrl_ln.bias'], CTRL_HIDDEN);

    const gRaw = linearVec(hc, t['assoc_mem.g_proj.weight'], t['assoc_mem.g_proj.bias'], N_HEADS * 2, CTRL_HIDDEN);
    const bRaw = linearVec(hc, t['assoc_mem.beta_proj.weight'], t['assoc_mem.beta_proj.bias'], N_HEADS * 3, CTRL_HIDDEN);
    const eRaw = linearVec(hc, t['assoc_mem.erase_proj.weight'], t['assoc_mem.erase_proj.bias'], N_HEADS, CTRL_HIDDEN);
    const logInvTauM = t['assoc_mem.log_inv_tau_m'];

    const gM = new Float32Array(N_HEADS);
    const betaM = new Float32Array(N_HEADS);
    const mErase = new Float32Array(N_HEADS);
    const dotActive = new Float32Array(N_HEADS);

    for (let h = 0; h < N_HEADS; h++) {
      const invTau = Math.exp(Math.max(-1.0, Math.min(3.0, logInvTauM[h])));
      // g gate: argmax of 2 logits (0 = HOLD -> 1.0, 1 = RESET -> 0.0)
      const zg0 = 6.0 * Math.tanh(gRaw[h * 2] / 6.0) * invTau;
      const zg1 = 6.0 * Math.tanh(gRaw[h * 2 + 1] / 6.0) * invTau;
      gM[h] = zg0 >= zg1 ? 1.0 : 0.0;

      // beta gate: argmax of 3 logits (0 -> 0.0, 1 -> 1.0, 2 -> 2.0)
      const zb0 = 6.0 * Math.tanh(bRaw[h * 3] / 6.0) * invTau;
      const zb1 = 6.0 * Math.tanh(bRaw[h * 3 + 1] / 6.0) * invTau;
      const zb2 = 6.0 * Math.tanh(bRaw[h * 3 + 2] / 6.0) * invTau;
      let bIdx = 0;
      if (zb1 > zb0 && zb1 >= zb2) bIdx = 1;
      else if (zb2 > zb0 && zb2 > zb1) bIdx = 2;
      betaM[h] = bIdx === 1 ? 1.0 : bIdx === 2 ? 2.0 : 0.0;

      mErase[h] = stretchedSigmoidSte(eRaw[h], 1.15);
      // Canonical v_active = I_4 -> dot_active[h] = r_pre[h, h]
      dotActive[h] = rPre[h * D_V + h];

      // Delta rule update on M[h]: M_dec = g * M_prev; delta_v = beta * (v_write - M_dec @ k); M_next = M_dec + outer(delta_v, k)
      const mHead = h * D_V * D_K;
      const kBase = h * D_K;
      if (gM[h] === 0.0) {
        next.M.fill(0.0, mHead, mHead + D_V * D_K);
      }
      if (betaM[h] > 0.0) {
        for (let v = 0; v < D_V; v++) {
          const mRow = mHead + v * D_K;
          let rDec = 0;
          if (gM[h] !== 0.0) {
            for (let j = 0; j < D_K; j++) rDec += next.M[mRow + j] * k[kBase + j];
          }
          const vWrite = v === h ? mErase[h] : 0.0;
          const dv = betaM[h] * (vWrite - rDec);
          for (let j = 0; j < D_K; j++) next.M[mRow + j] += dv * k[kBase + j];
        }
      }
    }

    // Novelty features (28 dims)
    const nov = new Float32Array(N_HEADS * D_V + 3 * N_HEADS);
    for (let i = 0; i < N_HEADS * D_V; i++) nov[i] = 3.0 * rPre[i];
    for (let h = 0; h < N_HEADS; h++) {
      nov[N_HEADS * D_V + h] = 4.0 * rNorm[h];
      nov[N_HEADS * D_V + N_HEADS + h] = 4.0 * rProbe[h];
      nov[N_HEADS * D_V + 2 * N_HEADS + h] = 4.0 * dotActive[h];
    }

    // Bank 1: DiscreteSymALU step (40 B)
    const hSem = linearVec(uSem, t['scalar_alu.in_sem.weight'], t['scalar_alu.in_sem.bias'], ALU_HIDDEN, D_SEM);
    for (let i = 0; i < ALU_HIDDEN; i++) hSem[i] = silu(hSem[i]);
    layerNormInPlace(hSem, t['scalar_alu.ln_sem.weight'], t['scalar_alu.ln_sem.bias'], ALU_HIDDEN);

    const hGate = linearVec(nov, t['scalar_alu.gate_nov.weight'], t['scalar_alu.gate_nov.bias'], ALU_HIDDEN, nov.length);
    const hNov = linearVec(nov, t['scalar_alu.in_nov.weight'], t['scalar_alu.in_nov.bias'], ALU_HIDDEN, nov.length);
    const hComb = new Float32Array(ALU_HIDDEN);
    for (let i = 0; i < ALU_HIDDEN; i++) {
      hComb[i] = hSem[i] * (2.0 * sigmoid(hGate[i])) + silu(hNov[i]);
    }
    const opRaw = linearVec(hComb, t['scalar_alu.op_proj.weight'], t['scalar_alu.op_proj.bias'], 5 * N_CH, ALU_HIDDEN);
    const logInvTauAlu = t['scalar_alu.log_inv_tau'];
    const phaseStep = t['scalar_alu.phase_step'];
    const ops = new Int32Array(N_CH);

    for (let c = 0; c < N_CH; c++) {
      const invTau = Math.exp(Math.max(-1.0, Math.min(3.0, logInvTauAlu[c])));
      let bestIdx = 0;
      let bestVal = -1e30;
      for (let o = 0; o < 5; o++) {
        const z = 6.0 * Math.tanh(opRaw[c * 5 + o] / 6.0) * invTau;
        if (z > bestVal) {
          bestVal = z;
          bestIdx = o;
        }
      }
      ops[c] = bestIdx;
      const a = bestIdx === 3 ? 0.0 : bestIdx === 4 ? -1.0 : 1.0;
      let inc = bestIdx === 1 ? 1.0 : bestIdx === 2 ? -1.0 : 0.0;
      if (c >= N_LIN) inc *= Math.tanh(phaseStep[c - N_LIN]);
      next.hAlu[c] = a * next.hAlu[c] + inc;
    }

    next.nChunks += 1;
    return {
      state: next,
      debug: { gM, betaM, mErase, ops, alpha, occ: next.headOccupancies() },
    };
  }

  // ---- Build z_mem [52] from SymState and query features ----
  buildQueryZMem(symState, xL0Scaled, xTapScaled, T) {
    const t = this.t;
    const { k: qC } = this._extractKey(xL0Scaled, xTapScaled, T);
    const { r: rQ, rNorm: normQ, rProbe: probeQ } = this._assocRead(symState.M, qC);
    const mOcc = symState.headOccupancies();

    // Scalar ALU readout (20 dims)
    const aluIn = new Float32Array(3 * N_LIN + 2 * N_PHASE);
    for (let i = 0; i < N_LIN; i++) {
      const v = symState.hAlu[i];
      aluIn[i] = 24.0 * Math.tanh(v / 24.0);
      aluIn[N_LIN + i] = 6.0 * Math.tanh(v / 6.0);
      aluIn[2 * N_LIN + i] = Math.tanh(v / 1.5);
    }
    for (let i = 0; i < N_PHASE; i++) {
      const ph = symState.hAlu[N_LIN + i];
      aluIn[3 * N_LIN + i] = Math.cos(ph) - 1.0;
      aluIn[3 * N_LIN + N_PHASE + i] = Math.sin(ph);
    }
    const sAlu = linearVec(aluIn, t['scalar_alu.out_proj.weight'], null, ALU_OUT_DIM, aluIn.length);

    const zMem = new Float32Array(D_MEM);
    let off = 0;
    zMem.set(sAlu, off);
    off += ALU_OUT_DIM;
    for (let i = 0; i < N_HEADS * D_V; i++) zMem[off++] = 3.0 * rQ[i];
    for (let h = 0; h < N_HEADS; h++) zMem[off++] = 4.0 * normQ[h];
    for (let h = 0; h < N_HEADS; h++) zMem[off++] = 4.0 * probeQ[h];
    for (let h = 0; h < N_HEADS; h++) zMem[off++] = 24.0 * Math.tanh(mOcc[h] / 24.0);
    for (let h = 0; h < N_HEADS; h++) zMem[off++] = 3.0 * Math.tanh(mOcc[h] / 2.0);
    return { zMem, normQ, probeQ, mOcc };
  }

  _computeSlot(layerKey, z) {
    const t = this.t;
    const p = `compute_slots.${layerKey}`;
    const g = linearVec(z, t[`${p}.w_gate.weight`], t[`${p}.w_gate.bias`], SLOT_HIDDEN, D_MEM);
    const u = linearVec(z, t[`${p}.w_up.weight`], t[`${p}.w_up.bias`], SLOT_HIDDEN, D_MEM);
    const act = new Float32Array(SLOT_HIDDEN);
    for (let i = 0; i < SLOT_HIDDEN; i++) act[i] = sigmoid(g[i]) * Math.tanh(u[i]);
    const dz = linearVec(act, t[`${p}.w_down.weight`], t[`${p}.w_down.bias`], D_MEM, SLOT_HIDDEN);
    const out = new Float32Array(D_MEM);
    for (let i = 0; i < D_MEM; i++) out[i] = z[i] + dz[i];
    return out;
  }

  // Compute readback delta [T, 1024] for layerKey ('L19', 'L22', or 'final')
  _readback(prefix, hidden, outScale, z, xSem, T) {
    const t = this.t;
    const wUp = linearVec(z, t[`${prefix}.w_up.weight`], t[`${prefix}.w_up.bias`], hidden, D_MEM);
    const actZ = new Float32Array(hidden);
    for (let i = 0; i < hidden; i++) actZ[i] = Math.tanh(0.5 * wUp[i]);

    const wCtxW = t[`${prefix}.w_ctx.weight`];
    const wCtxB = t[`${prefix}.w_ctx.bias`];
    const wDownW = t[`${prefix}.w_down.weight`];

    const delta = new Float32Array(T * D_MODEL);
    const xCtx = new Float32Array(D_MODEL);
    const gated = new Float32Array(hidden);

    for (let s = 0; s < T; s++) {
      const base = s * D_MODEL;
      let ss = 0;
      for (let d = 0; d < D_MODEL; d++) {
        const v = xSem[base + d];
        ss += v * v;
      }
      const inv = 1.0 / Math.max(Math.sqrt(ss + 1e-6), 1e-4);
      for (let d = 0; d < D_MODEL; d++) xCtx[d] = xSem[base + d] * inv;

      for (let h = 0; h < hidden; h++) {
        let acc = wCtxB[h];
        const row = h * D_MODEL;
        for (let d = 0; d < D_MODEL; d++) acc += wCtxW[row + d] * xCtx[d];
        gated[h] = sigmoid(acc) * actZ[h];
      }
      for (let d = 0; d < D_MODEL; d++) {
        let acc = 0;
        const row = d * hidden;
        for (let h = 0; h < hidden; h++) acc += wDownW[row + h] * gated[h];
        delta[base + d] = outScale * acc;
      }
    }
    return delta;
  }

  prepareReadbackZ(zMem) {
    const z19 = this._computeSlot('L19', zMem);
    const z22 = this._computeSlot('L22', z19);
    return { z19, z22 };
  }

  readbackL19(z19, hPre, T) {
    return this._readback('readbacks.L19', RB_MID_HIDDEN, RB_MID_SCALE, z19, hPre, T);
  }

  readbackL22(z22, hPre, T) {
    return this._readback('readbacks.L22', RB_MID_HIDDEN, RB_MID_SCALE, z22, hPre, T);
  }

  readbackFinal(z22, xNorm, T) {
    return this._readback('final_readback', RB_FINAL_HIDDEN, RB_FINAL_SCALE, z22, xNorm, T);
  }
}
