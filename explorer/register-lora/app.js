// RegisterLoRA WebGPU Demo Controller
// Connects pure-WebGPU Qwen3.5-0.8B-4bit + real RegisterLoRA 16.04 KiB sidecar to the minimalist UI.

import { QwenTokenizer } from './tokenizer.js';
import { RegisterLoRAAdapter, SymState, encodeSafetensorsSymState } from './register_lora.js';
import { DEFAULT_HF_BASE, loadTokenizerJson, loadQwen35WeightsToGPU } from './weights.js';
import { WebGPUQwenEngine } from './webgpu_qwen.js';

const SYSTEM_PROMPT =
  'You are an autonomous software engineering agent tracking repository build state ' +
  'and modified source files across multi-turn tool outputs. Follow instructions concisely.';

const DISTRACTOR_CHUNKS = [
  '[tool:edit_file] Revised non-code document `SECURITY.md` (+8/-1 lines): refreshed examples and headings.',
  'Quick question: why does `resolve_route` log a warning when the cache is cold? (Just answer briefly, no file edits.)',
  '[tool:edit_file] Updated text file `docs/architecture.md` (5 lines added, 2 removed) for documentation clarity.',
  'Quick question: how does `flush_wal` handle disk full errors? (Just answer briefly, no file edits.)',
  '[tool:edit_file] Revised non-code document `CONTRIBUTING.md` (+11/-2 lines): refreshed examples and headings.',
  'Quick question: why does `verify_sig` reject expired timestamps during replay? (Just answer briefly, no file edits.)',
  '[tool:edit_file] Updated text file `docs/release_notes.md` (7 lines added, 1 removed) for documentation clarity.',
  'Quick question: what does `compact_log` do when the segment index exceeds threshold? (Just answer briefly, no file edits.)',
];

const NEEDLE_TEMPLATES = {
  'pkg/cache.go': '[tool:edit_file] Modified source module `pkg/cache.go` (+14/-3 LOC) around `evict_lru`.',
  'pkg/worker.go': '[tool:edit_file] Modified source module `pkg/worker.go` (+22/-5 LOC) around `handle_timeout`.',
  'net/socket.rs': '[tool:edit_file] Modified source module `net/socket.rs` (+12/-3 LOC) around `encode_frame`.',
  'services/billing.py': '[tool:edit_file] Modified source module `services/billing.py` (+9/-2 LOC) around `verify_sig`.',
};

const DUP_TEMPLATES = {
  'pkg/cache.go': '[tool:edit_file] Patched code unit `pkg/cache.go` (+3/-1 diff) adjusting `evict_lru` logic.',
  'pkg/worker.go': '[tool:edit_file] Patched code unit `pkg/worker.go` (+4/-2 diff) adjusting `handle_timeout` logic.',
  'net/socket.rs': '[tool:edit_file] Patched code unit `net/socket.rs` (+5/-1 diff) adjusting `encode_frame` logic.',
  'services/billing.py': '[tool:edit_file] Patched code unit `services/billing.py` (+3/-1 diff) adjusting `verify_sig` logic.',
};

// Optional ?modelBase=... override for local/offline verification
const urlParams = new URLSearchParams(window.location.search);
const MODEL_BASE = urlParams.get('modelBase') || DEFAULT_HF_BASE;

// State
let tokenizer = null;
let engine = null;
let liveSymState = new SymState();
let selectedTargetTokens = 1000;
let selectedQueryFile = 'pkg/cache.go';
let plantedFiles = new Set(['pkg/cache.go', 'pkg/worker.go']);
let abortRun = false;
let isRunning = false;

// DOM refs
const $ = (id) => document.getElementById(id);
const btnLoad = $('btn-load');
const btnRun = $('btn-run');
const btnStop = $('btn-stop');
const btnQuery = $('btn-query');
const btnSaveState = $('btn-save-state');
const inputLoadState = $('input-load-state');
const statusLine = $('status-line');
const loadProgress = $('load-progress');
const loadLabel = $('load-label');
const loadPct = $('load-pct');
const loadFill = $('load-fill');
const webgpuWarn = $('webgpu-warning');
const depthSlider = $('depth-slider');
const depthLabel = $('depth-label');
const horizonChunks = $('horizon-chunks');
const needleCount = $('needle-count');
const timelineBar = $('timeline-bar');
const chunkPreview = $('chunk-preview');
const streamProgressTxt = $('stream-progress-txt');
const mTokens = $('m-tokens');
const mState = $('m-state');
const mKv = $('m-kv');
const mSpeed = $('m-speed');
const outRl = $('out-rl');
const outBase = $('out-base');
const metaRl = $('meta-rl');
const metaBase = $('meta-base');
const verdictRl = $('verdict-rl');
const verdictBase = $('verdict-base');

function showError(msg) {
  webgpuWarn.textContent = msg;
  webgpuWarn.hidden = false;
}

function getSelectedNeedles() {
  const boxes = [...document.querySelectorAll('#needle-list input[type="checkbox"]:checked')];
  return boxes.map((b) => b.value);
}

function buildHaystackPlan() {
  const needles = getSelectedNeedles();
  const includeDup = $('opt-dup').checked;
  const approxToksPerChunk = 42;
  const totalChunks = Math.max(8, Math.round(selectedTargetTokens / approxToksPerChunk));
  const depthPct = Number(depthSlider.value) / 100;

  const plan = [];
  for (let i = 0; i < totalChunks; i++) {
    plan.push({ text: DISTRACTOR_CHUNKS[i % DISTRACTOR_CHUNKS.length], isNeedle: false, label: 'distractor' });
  }

  // Place first needle at exact user depth%, space remaining needles cleanly across first 75%
  if (needles.length > 0) {
    const firstIdx = Math.max(0, Math.min(totalChunks - 2, Math.floor(depthPct * totalChunks)));
    plan[firstIdx] = { text: NEEDLE_TEMPLATES[needles[0]], isNeedle: true, label: needles[0] };

    for (let k = 1; k < needles.length; k++) {
      const span = Math.max(1, totalChunks - 2 - firstIdx);
      const pos = Math.min(totalChunks - 1, firstIdx + Math.max(k, Math.floor((k / needles.length) * span * 0.72)));
      plan[pos] = { text: NEEDLE_TEMPLATES[needles[k]], isNeedle: true, label: needles[k] };
    }

    if (includeDup) {
      const dupPos = Math.min(totalChunks - 1, firstIdx + Math.max(2, Math.floor(totalChunks * 0.45)));
      if (!plan[dupPos].isNeedle) {
        plan[dupPos] = { text: DUP_TEMPLATES[needles[0]], isNeedle: true, label: `${needles[0]} (dup)` };
      }
      const docPos = Math.min(totalChunks - 1, firstIdx + 1);
      if (!plan[docPos].isNeedle) {
        plan[docPos] = { text: DISTRACTOR_CHUNKS[0], isNeedle: false, label: 'SECURITY.md (doc)' };
      }
    }
  }
  return { plan, needles };
}

function updateConfigUI() {
  const needles = getSelectedNeedles();
  const approxChunks = Math.max(8, Math.round(selectedTargetTokens / 42));
  horizonChunks.textContent = `${approxChunks} chunks`;
  const depthPct = Number(depthSlider.value);
  const firstIdx = Math.max(1, Math.floor((depthPct / 100) * approxChunks));
  depthLabel.textContent = `${depthPct}% (chunk ${firstIdx}/${approxChunks})`;
  needleCount.textContent = `${needles.length} source ${needles.length === 1 ? 'file' : 'files'}`;

  // Update timeline preview cells (cap DOM cells at 80 for crisp rendering at 32K)
  const { plan } = buildHaystackPlan();
  renderTimeline(plan, -1);
  syncTargetButtons(needles);
}

function syncTargetButtons(needles) {
  const seg = $('target-seg');
  const candidates = [...needles.slice(0, 2)];
  if (!candidates.length) candidates.push('pkg/cache.go');
  if (candidates.length < 2) candidates.push(candidates[0] === 'pkg/worker.go' ? 'pkg/cache.go' : 'pkg/worker.go');
  candidates.push('SECURITY.md', 'pkg/queue.go');
  if (!candidates.includes(selectedQueryFile)) selectedQueryFile = candidates[0];

  seg.innerHTML = '';
  for (const f of candidates) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.setAttribute('role', 'radio');
    btn.setAttribute('aria-checked', String(f === selectedQueryFile));
    btn.dataset.file = f;
    btn.textContent = f;
    btn.addEventListener('click', async () => {
      seg.querySelectorAll('button').forEach((b) => b.setAttribute('aria-checked', 'false'));
      btn.setAttribute('aria-checked', 'true');
      selectedQueryFile = f;
      if (engine && !isRunning && liveSymState.nChunks > 0) {
        isRunning = true;
        btnQuery.disabled = true;
        btnRun.disabled = true;
        try {
          await runSideBySideQuery(selectedQueryFile);
        } finally {
          isRunning = false;
          btnQuery.disabled = false;
          btnRun.disabled = false;
        }
      }
    });
    seg.appendChild(btn);
  }
}

function renderTimeline(plan, currentIdx) {
  const maxBins = Math.min(plan.length, 64);
  timelineBar.innerHTML = '';
  const step = plan.length / maxBins;
  for (let b = 0; b < maxBins; b++) {
    const lo = Math.floor(b * step);
    const hi = Math.max(lo + 1, Math.floor((b + 1) * step));
    let hasNeedle = false;
    let isActive = false;
    let isDone = currentIdx >= hi - 1;
    for (let i = lo; i < hi && i < plan.length; i++) {
      if (plan[i].isNeedle) hasNeedle = true;
      if (i === currentIdx) isActive = true;
    }
    const cell = document.createElement('div');
    cell.className = 'tl-cell' + (hasNeedle ? ' needle' : '') + (isDone ? ' done' : '') + (isActive ? ' active' : '');
    timelineBar.appendChild(cell);
  }
}

function updateHeadBars(symState) {
  const occ = symState.headOccupancies();
  for (let h = 0; h < 4; h++) {
    $(`h${h}-occ`).textContent = occ[h].toFixed(2);
    const pct = Math.min(100, (occ[h] / 4.0) * 100);
    $(`h${h}-bar`).style.width = `${pct.toFixed(1)}%`;
  }
}

function formatQueryPrompt(targetFile) {
  const q =
    `Workspace audit for \`${targetFile}\`: emit strictly one JSON object with "action" ` +
    `(run_tests, fix_code, or git_commit), "modified_src_count" for how many distinct code files ` +
    `remain untested since the most recent green suite, and "target_file_dirty" indicating if \`${targetFile}\` is currently dirty.`;
  return tokenizer.formatSystem(SYSTEM_PROMPT) + tokenizer.formatUser(q) + tokenizer.formatAssistantPrefix(true);
}

function evaluateJsonOutput(rawText, expectedCount, expectedDirty) {
  try {
    const m = rawText.match(/\{[\s\S]*\}/);
    if (!m) return { ok: false, label: 'Invalid JSON' };
    const obj = JSON.parse(m[0]);
    const okCount = Number(obj.modified_src_count) === expectedCount;
    const okDirty = Boolean(obj.target_file_dirty) === expectedDirty;
    if (okCount && okDirty) return { ok: true, label: 'Exact match' };
    if (okDirty) return { ok: false, label: `Count ${obj.modified_src_count} vs ${expectedCount}` };
    return { ok: false, label: 'Forgotten' };
  } catch {
    return { ok: false, label: 'Parse error' };
  }
}

// ---- Load Model into WebGPU ----
async function loadModel() {
  webgpuWarn.hidden = true;
  if (!navigator.gpu) {
    showError('WebGPU is not available in this browser. Try Chrome 113+, Edge 113+, or Safari 18+ on macOS/Windows.');
    return;
  }

  btnLoad.disabled = true;
  btnLoad.textContent = 'Loading...';
  loadProgress.hidden = false;

  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU GPU adapter found on this device.');

    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 256 * 1024 * 1024),
        maxBufferSize: Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024),
      },
    });

    loadLabel.textContent = 'Loading tokenizer & RegisterLoRA adapter...';
    const [tokJson, rlAdapter] = await Promise.all([
      loadTokenizerJson(MODEL_BASE),
      RegisterLoRAAdapter.load(
        './assets/register_lora_qwen35_08b_coding_s101.safetensors',
        './assets/qr_projections_f16.bin'
      ),
    ]);
    tokenizer = new QwenTokenizer(tokJson);

    loadLabel.textContent = 'Streaming Qwen 3.5 0.8B (4-bit)...';
    const weights = await loadQwen35WeightsToGPU(device, MODEL_BASE, ({ loaded, total, cached }) => {
      const pct = Math.min(100, Math.round((loaded / Math.max(1, total)) * 100));
      loadPct.textContent = `${pct}%`;
      loadFill.style.width = `${pct}%`;
      const mbLoaded = (loaded / 1e6).toFixed(0);
      const mbTotal = (total / 1e6).toFixed(0);
      loadLabel.textContent = cached
        ? `Restoring from browser cache (${mbLoaded} / ${mbTotal} MB)`
        : `Streaming weights (${mbLoaded} / ${mbTotal} MB)`;
    });

    loadLabel.textContent = 'Compiling WebGPU shaders...';
    engine = new WebGPUQwenEngine(device, weights, rlAdapter);
    liveSymState = new SymState();

    btnLoad.textContent = 'Model ready';
    loadProgress.hidden = true;
    statusLine.textContent =
      'Qwen 3.5 0.8B (4-bit) and the 290K RegisterLoRA adapter are loaded on your GPU. Pick a haystack length and run.';
    btnRun.disabled = false;
    btnQuery.disabled = false;
    btnSaveState.disabled = false;
    chunkPreview.textContent = 'Ready. Click "Stream haystack & query" to ingest chunks with 0 B KV carried.';
  } catch (err) {
    console.error(err);
    showError(`Failed to initialize WebGPU engine: ${err.message}`);
    btnLoad.disabled = false;
    btnLoad.textContent = 'Retry loading model';
    loadProgress.hidden = true;
  }
}

// ---- Stream Haystack & Query ----
async function runHaystack() {
  if (!engine || isRunning) return;
  const { plan, needles } = buildHaystackPlan();
  plantedFiles = new Set(needles);

  isRunning = true;
  abortRun = false;
  btnRun.disabled = true;
  btnQuery.disabled = true;
  btnStop.hidden = false;

  liveSymState = new SymState();
  updateHeadBars(liveSymState);
  mTokens.textContent = '0';
  mKv.textContent = '0 B';
  mSpeed.textContent = '--';
  outRl.textContent = 'Streaming haystack...';
  outRl.className = 'rl-code';
  outBase.textContent = 'Waiting for stream...';
  outBase.className = 'rl-code';
  verdictRl.textContent = '';
  verdictBase.textContent = '';
  metaRl.textContent = '';
  metaBase.textContent = '';

  let totalTokens = 0;
  const tStart = performance.now();

  try {
    for (let i = 0; i < plan.length; i++) {
      if (abortRun) break;
      const item = plan[i];
      const formatted =
        tokenizer.formatUser(item.text) +
        tokenizer.formatAssistantPrefix(false) +
        'Noted.' +
        tokenizer.formatAssistantEnd();
      const ids = tokenizer.encode(formatted);

      renderTimeline(plan, i);
      streamProgressTxt.textContent = `Chunk ${i + 1} / ${plan.length}`;
      chunkPreview.textContent = `[${i + 1}/${plan.length}] ${item.text}`;

      const { state } = await engine.ingestChunk(ids, liveSymState);
      liveSymState = state;
      totalTokens += ids.length;

      const elapsedSec = Math.max(0.001, (performance.now() - tStart) / 1000);
      mTokens.textContent = totalTokens.toLocaleString();
      mState.textContent = `${(liveSymState.nbytes / 1024).toFixed(2)} KiB`;
      mKv.textContent = '0 B';
      mSpeed.textContent = `${Math.round(totalTokens / elapsedSec).toLocaleString()} tok/s`;
      updateHeadBars(liveSymState);
    }

    renderTimeline(plan, plan.length);
    streamProgressTxt.textContent = abortRun
      ? `Stopped (${totalTokens.toLocaleString()} tok)`
      : `${plan.length} chunks · ${totalTokens.toLocaleString()} tok`;

    if (!abortRun) {
      await runSideBySideQuery(selectedQueryFile);
    }
  } catch (err) {
    console.error(err);
    showError(`Runtime error during stream: ${err.message}`);
  } finally {
    isRunning = false;
    btnRun.disabled = false;
    btnQuery.disabled = false;
    btnStop.hidden = true;
  }
}

async function runSideBySideQuery(targetFile) {
  if (!engine) return;
  const promptStr = formatQueryPrompt(targetFile);
  const promptIds = tokenizer.encode(promptStr);
  const expCount = plantedFiles.size;
  const expDirty = plantedFiles.has(targetFile);

  outRl.textContent = '';
  outRl.className = 'rl-code';
  verdictRl.textContent = 'Generating...';
  verdictRl.className = 'rl-verdict';

  outBase.textContent = '';
  outBase.className = 'rl-code';
  verdictBase.textContent = 'Queued';
  verdictBase.className = 'rl-verdict';

  // 1. Query WITH RegisterLoRA 16.04 KiB state
  const t0 = performance.now();
  const resRl = await engine.generate(promptIds, liveSymState, {
    useAdapter: true,
    maxTokens: 48,
    stopIds: tokenizer.stopIds,
    stopOnCloseBrace: true,
    tokenizer,
    onToken: (piece) => {
      outRl.textContent += piece;
    },
  });
  const msRl = performance.now() - t0;
  const vRl = evaluateJsonOutput(resRl.text, expCount, expDirty);
  verdictRl.textContent = vRl.label;
  verdictRl.className = `rl-verdict ${vRl.ok ? 'ok' : 'err'}`;
  outRl.className = `rl-code ${vRl.ok ? 'ok' : 'err'}`;
  metaRl.textContent = `${resRl.outIds.length} tokens in ${msRl.toFixed(0)} ms (${((resRl.outIds.length / Math.max(1, msRl)) * 1000).toFixed(1)} tok/s)`;

  // 2. Query WITHOUT adapter (Stock Qwen 3.5 0.8B Zero-KV)
  verdictBase.textContent = 'Generating...';
  const t1 = performance.now();
  const resBase = await engine.generate(promptIds, new SymState(), {
    useAdapter: false,
    maxTokens: 48,
    stopIds: tokenizer.stopIds,
    stopOnCloseBrace: true,
    tokenizer,
    onToken: (piece) => {
      outBase.textContent += piece;
    },
  });
  const msBase = performance.now() - t1;
  const vBase = evaluateJsonOutput(resBase.text, expCount, expDirty);
  verdictBase.textContent = vBase.label;
  verdictBase.className = `rl-verdict ${vBase.ok ? 'ok' : 'err'}`;
  outBase.className = `rl-code ${vBase.ok ? 'ok' : 'err'}`;
  metaBase.textContent = `${resBase.outIds.length} tokens in ${msBase.toFixed(0)} ms (${((resBase.outIds.length / Math.max(1, msBase)) * 1000).toFixed(1)} tok/s)`;
}

// ---- Wire Controls ----
btnLoad.addEventListener('click', loadModel);
btnRun.addEventListener('click', runHaystack);
btnStop.addEventListener('click', () => {
  abortRun = true;
});

btnQuery.addEventListener('click', async () => {
  if (!engine || isRunning) return;
  isRunning = true;
  btnQuery.disabled = true;
  btnRun.disabled = true;
  try {
    await runSideBySideQuery(selectedQueryFile);
  } finally {
    isRunning = false;
    btnQuery.disabled = false;
    btnRun.disabled = false;
  }
});

// Horizon segmented toggle
document.querySelectorAll('#horizon-seg button').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#horizon-seg button').forEach((b) => b.setAttribute('aria-checked', 'false'));
    btn.setAttribute('aria-checked', 'true');
    selectedTargetTokens = Number(btn.dataset.tokens);
    updateConfigUI();
  });
});

// Target file buttons are bound dynamically in syncTargetButtons()

depthSlider.addEventListener('input', updateConfigUI);
document.querySelectorAll('#needle-list input, #opt-dup').forEach((el) => {
  el.addEventListener('change', updateConfigUI);
});

// Portable 16.04 KiB .safetensors Save / Load (compatible with Python MLX & PyTorch!)
btnSaveState.addEventListener('click', () => {
  const bytes = encodeSafetensorsSymState(liveSymState);
  const blob = new Blob([bytes], { type: 'application/octet-stream' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `register_lora_state_${liveSymState.nChunks}chunks_16kib.safetensors`;
  a.click();
  URL.revokeObjectURL(url);
});

inputLoadState.addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  try {
    const ab = await file.arrayBuffer();
    liveSymState = SymState.fromSafetensors(ab);
    updateHeadBars(liveSymState);
    streamProgressTxt.textContent = `Loaded ${file.name} (${liveSymState.nChunks} chunks)`;
    mState.textContent = `${(liveSymState.nbytes / 1024).toFixed(2)} KiB`;
    if (engine && !isRunning) await runSideBySideQuery(selectedQueryFile);
  } catch (err) {
    showError(`Could not load state file: ${err.message}`);
  }
  inputLoadState.value = '';
});

// Expose debug handle for automated WebGPU verification
window.__REGISTER_LORA_DEMO__ = {
  loadModel,
  runHaystack,
  runSideBySideQuery,
  getEngine: () => engine,
  getState: () => liveSymState,
  getTokenizer: () => tokenizer,
};

updateConfigUI();
