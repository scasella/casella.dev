// Streaming HTTP Range Loader + OPFS Cache for `mlx-community/Qwen3.5-0.8B-4bit`
// Fetches ONLY `language_model.*` tensors (424 MB, skipping the 201 MB vision encoder).

export const DEFAULT_HF_BASE = 'https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit/resolve/main';
const OPFS_DIR = 'qwen35-08b-4bit-v1';

async function getOpfsDir() {
  try {
    if (!navigator.storage || !navigator.storage.getDirectory) return null;
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(OPFS_DIR, { create: true });
  } catch {
    return null;
  }
}

async function readOpfsFile(dir, name) {
  if (!dir) return null;
  try {
    const fh = await dir.getFileHandle(name);
    const file = await fh.getFile();
    return await file.arrayBuffer();
  } catch {
    return null;
  }
}

async function writeOpfsFile(dir, name, data) {
  if (!dir) return;
  try {
    const fh = await dir.getFileHandle(name, { create: true });
    const writable = await fh.createWritable();
    await writable.write(data);
    await writable.close();
  } catch {
    // Non-fatal: continue without persistent cache if storage quota denied
  }
}

export async function clearModelCache() {
  try {
    if (!navigator.storage || !navigator.storage.getDirectory) return;
    const root = await navigator.storage.getDirectory();
    await root.removeEntry(OPFS_DIR, { recursive: true });
  } catch {
    // ignore
  }
}

export async function loadTokenizerJson(baseUrl = DEFAULT_HF_BASE, onProgress = null) {
  const dir = await getOpfsDir();
  const cached = await readOpfsFile(dir, 'tokenizer.json');
  if (cached) {
    onProgress?.({ stage: 'tokenizer', loaded: cached.byteLength, total: cached.byteLength, cached: true });
    return JSON.parse(new TextDecoder('utf-8').decode(cached));
  }
  const resp = await fetch(`${baseUrl}/tokenizer.json`);
  if (!resp.ok) throw new Error(`Failed to fetch tokenizer.json (${resp.status})`);
  const buf = await resp.arrayBuffer();
  await writeOpfsFile(dir, 'tokenizer.json', buf);
  onProgress?.({ stage: 'tokenizer', loaded: buf.byteLength, total: buf.byteLength, cached: false });
  return JSON.parse(new TextDecoder('utf-8').decode(buf));
}

function bf16BytesToF32(u8) {
  const n = u8.byteLength >> 1;
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const u32 = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    u32[i] = dv.getUint16(i * 2, true) << 16;
  }
  return new Float32Array(u32.buffer);
}

function createGpuBuffer(device, srcBytes, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST) {
  const alignedSize = (srcBytes.byteLength + 3) & ~3;
  const buf = device.createBuffer({ size: Math.max(4, alignedSize), usage });
  if (srcBytes.byteLength === alignedSize) {
    device.queue.writeBuffer(buf, 0, srcBytes);
  } else {
    const padded = new Uint8Array(alignedSize);
    padded.set(srcBytes);
    device.queue.writeBuffer(buf, 0, padded);
  }
  return buf;
}

function makeRangePlans(header) {
  const entries = [];
  for (const [k, info] of Object.entries(header)) {
    if (!k.startsWith('language_model.')) continue;
    entries.push({ key: k, dtype: info.dtype, shape: info.shape, start: info.data_offsets[0], end: info.data_offsets[1] });
  }
  entries.sort((a, b) => a.start - b.start);

  // Coalesce nearby tensors (gap <= 256 KiB) into contiguous chunks (cap ~32 MiB per fetch except embed_tokens)
  const ranges = [];
  for (const e of entries) {
    const last = ranges[ranges.length - 1];
    const gap = last ? e.start - last.end : Infinity;
    const newSpan = last ? Math.max(last.end, e.end) - last.start : Infinity;
    if (last && gap <= 262144 && (newSpan <= 36 * 1024 * 1024 || last.items.length === 0)) {
      last.end = Math.max(last.end, e.end);
      last.items.push(e);
    } else {
      ranges.push({ start: e.start, end: e.end, items: [e] });
    }
  }
  return ranges;
}

async function fetchRangeStreaming(url, byteStart, byteEnd, onBytes) {
  const resp = await fetch(url, {
    headers: { Range: `bytes=${byteStart}-${byteEnd - 1}` },
  });
  if (!resp.ok && resp.status !== 206) {
    throw new Error(`HTTP Range fetch failed (${resp.status}) for ${byteStart}-${byteEnd}`);
  }
  const expected = byteEnd - byteStart;
  if (!resp.body) {
    const ab = await resp.arrayBuffer();
    onBytes?.(ab.byteLength);
    return new Uint8Array(ab);
  }
  const out = new Uint8Array(expected);
  const reader = resp.body.getReader();
  let off = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (off + value.byteLength <= expected) {
      out.set(value, off);
    }
    off += value.byteLength;
    onBytes?.(value.byteLength);
  }
  return out;
}

export async function loadQwen35WeightsToGPU(device, baseUrl = DEFAULT_HF_BASE, onProgress = null) {
  const dir = await getOpfsDir();
  const modelUrl = `${baseUrl}/model.safetensors`;

  // 1. Load safetensors header
  let headerBuf = await readOpfsFile(dir, 'header.bin');
  let headerLen;
  if (!headerBuf) {
    const probe = await fetchRangeStreaming(modelUrl, 0, 8);
    headerLen = Number(new DataView(probe.buffer, probe.byteOffset, 8).getBigUint64(0, true));
    const hBytes = await fetchRangeStreaming(modelUrl, 8, 8 + headerLen);
    const full = new Uint8Array(8 + headerLen);
    full.set(probe, 0);
    full.set(hBytes, 8);
    headerBuf = full.buffer;
    await writeOpfsFile(dir, 'header.bin', full);
  } else {
    headerLen = Number(new DataView(headerBuf, 0, 8).getBigUint64(0, true));
  }

  const header = JSON.parse(new TextDecoder('utf-8').decode(new Uint8Array(headerBuf, 8, headerLen)));
  const dataBase = 8 + headerLen;
  const ranges = makeRangePlans(header);
  const totalBytes = ranges.reduce((s, r) => s + (r.end - r.start), 0);

  const gpuTensors = new Map();
  let loadedBytes = 0;

  // Store small 1D norms/biases/conv1d as F32 GPUBuffers; keep Q4 weights (U32) & BF16 scales/biases packed!
  const uploadItem = (item, sliceU8) => {
    const k = item.key;
    const isSmall1D =
      k.endsWith('.input_layernorm.weight') ||
      k.endsWith('.post_attention_layernorm.weight') ||
      k.endsWith('.q_norm.weight') ||
      k.endsWith('.k_norm.weight') ||
      k.endsWith('.linear_attn.norm.weight') ||
      k.endsWith('.linear_attn.dt_bias') ||
      k.endsWith('.linear_attn.conv1d.weight') ||
      k === 'language_model.model.norm.weight';

    if (isSmall1D && item.dtype === 'BF16') {
      const f32 = bf16BytesToF32(sliceU8);
      gpuTensors.set(k, createGpuBuffer(device, new Uint8Array(f32.buffer)));
    } else {
      gpuTensors.set(k, createGpuBuffer(device, sliceU8));
    }
  };

  // Fetch ranges with bounded concurrency (3 parallel Range streams)
  let nextIdx = 0;
  let allCached = true;

  async function worker() {
    while (true) {
      const idx = nextIdx++;
      if (idx >= ranges.length) return;
      const r = ranges[idx];
      const cacheName = `lm_range_${idx}.bin`;
      let rangeU8;
      const cached = await readOpfsFile(dir, cacheName);
      if (cached && cached.byteLength === r.end - r.start) {
        rangeU8 = new Uint8Array(cached);
        loadedBytes += rangeU8.byteLength;
        onProgress?.({ stage: 'weights', loaded: loadedBytes, total: totalBytes, cached: allCached });
      } else {
        allCached = false;
        rangeU8 = await fetchRangeStreaming(modelUrl, dataBase + r.start, dataBase + r.end, (delta) => {
          loadedBytes += delta;
          onProgress?.({ stage: 'weights', loaded: loadedBytes, total: totalBytes, cached: false });
        });
        await writeOpfsFile(dir, cacheName, rangeU8);
      }

      for (const item of r.items) {
        const localStart = item.start - r.start;
        const localEnd = item.end - r.start;
        uploadItem(item, rangeU8.subarray(localStart, localEnd));
      }
      // Help GC release RAM immediately after uploading to WebGPU
      rangeU8 = null;
    }
  }

  const workers = [worker(), worker(), worker()];
  await Promise.all(workers);

  // Organize structured layer handles
  const getQ4 = (prefix) => ({
    w: gpuTensors.get(`${prefix}.weight`),
    s: gpuTensors.get(`${prefix}.scales`),
    b: gpuTensors.get(`${prefix}.biases`),
  });

  const layers = [];
  for (let i = 0; i < 24; i++) {
    const p = `language_model.model.layers.${i}`;
    const isFull = (i + 1) % 4 === 0;
    const layer = {
      idx: i,
      isFull,
      inNorm: gpuTensors.get(`${p}.input_layernorm.weight`),
      postNorm: gpuTensors.get(`${p}.post_attention_layernorm.weight`),
      mlpGate: getQ4(`${p}.mlp.gate_proj`),
      mlpUp: getQ4(`${p}.mlp.up_proj`),
      mlpDown: getQ4(`${p}.mlp.down_proj`),
    };
    if (isFull) {
      layer.qProj = getQ4(`${p}.self_attn.q_proj`);
      layer.kProj = getQ4(`${p}.self_attn.k_proj`);
      layer.vProj = getQ4(`${p}.self_attn.v_proj`);
      layer.oProj = getQ4(`${p}.self_attn.o_proj`);
      layer.qNorm = gpuTensors.get(`${p}.self_attn.q_norm.weight`);
      layer.kNorm = gpuTensors.get(`${p}.self_attn.k_norm.weight`);
    } else {
      layer.inQkv = getQ4(`${p}.linear_attn.in_proj_qkv`);
      layer.inZ = getQ4(`${p}.linear_attn.in_proj_z`);
      layer.inB = getQ4(`${p}.linear_attn.in_proj_b`);
      layer.inA = getQ4(`${p}.linear_attn.in_proj_a`);
      layer.outProj = getQ4(`${p}.linear_attn.out_proj`);
      layer.conv1dW = gpuTensors.get(`${p}.linear_attn.conv1d.weight`);
      layer.aLog = gpuTensors.get(`${p}.linear_attn.A_log`);
      layer.dtBias = gpuTensors.get(`${p}.linear_attn.dt_bias`);
      layer.normW = gpuTensors.get(`${p}.linear_attn.norm.weight`);
    }
    layers.push(layer);
  }

  return {
    embed: getQ4('language_model.model.embed_tokens'),
    finalNorm: gpuTensors.get('language_model.model.norm.weight'),
    layers,
    totalBytes,
  };
}
