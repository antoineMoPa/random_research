import { logWebGLResources } from '../../../lib/webgl-context-log.mjs?v=3';
import { createSharedAttentionPreview, isAttentionComparison } from './attention-model.mjs?v=24';
import { assetGroups } from './assets.mjs?v=10';
import { createLayerInspector } from './layer-images.mjs?v=13';
import { createMeshRenderer } from './mesh.mjs?v=19';
import { createRaySamples } from './ray-samples.mjs?v=1';
import { WebGLPixelReadError } from './readback.mjs?v=3';
import { measureRgba } from './quality.mjs?v=10';
import {
  ACTIVATION_NAME, ATTENTION_SIZES, CHAINED_ATTENTION_VARIANT, DEFAULT_ATTENTION_SIZE,
  DEFAULT_HIDDEN_SIZE, HIDDEN_SIZES, TRANSFORMER_ATTENTION_VARIANT, VARIANTS, attentionShape,
} from './network.mjs?v=11';
import { CAPTURE_GRID, COMPONENTS, RAY_ENCODING, RAYS_PER_BATCH, orbitView, rayGrid, trainingView } from './rays.mjs?v=10';

const get = id => document.getElementById(id);
const asset = get('asset');
const target = get('target');
const prediction = get('prediction');
const lodMesh = get('lod-mesh');
const resolution = get('resolution');
const maxRenderSize = Math.max(...Array.from(resolution.options, option => Number(option.value)));
const viewCount = get('view-count');
const variantSelect = get('variant');
const hiddenSizeSelect = get('hidden-size');
const attentionSizeSelect = get('attention-size');
const yaw = get('yaw');
const elevation = get('elevation');
const size = get('size');
const auto = get('auto');
const rate = get('rate');
const dropout = get('dropout-rate');
const trainButton = get('train');
const stepButton = get('step');
const resetButton = get('reset');
const status = get('status');
const chart = get('loss-chart');
const plot = chart.getContext('2d');
const targetContext = target.getContext('2d', { willReadFrequently: true });
const lodContext = lodMesh.getContext('2d');
const capture = new OffscreenCanvas(CAPTURE_GRID, CAPTURE_GRID);
const captureContext = capture.getContext('2d', { willReadFrequently: true });
const assets = new Map();
const samples = createRaySamples();
const formatter = new Intl.NumberFormat();
const rayEncoding = RAY_ENCODING.VIEW_PLANE;
const chainedExperiment = new URLSearchParams(location.search).get('experiment') === CHAINED_ATTENTION_VARIANT;
const startingVariant = TRANSFORMER_ATTENTION_VARIANT;
const nextFrame = () => new Promise(resolve => requestAnimationFrame(resolve));
const kib = bytes => `${(bytes / 1024).toFixed(1)} KiB`;
const channelMetrics = ['r', 'g', 'b', 'a'].map(channel => get(`mae-${channel}`));
const layerInspector = createLayerInspector(get('activation-images'), get('weight-images'));

let mesh, shader, activeAsset, view;
let trainingFrame, trainingFence;
let contextLost = false;
let activeVariant = startingVariant;
let hiddenSize = DEFAULT_HIDDEN_SIZE;
let attentionSize = VARIANTS[startingVariant].defaultAttentionSize ?? DEFAULT_ATTENTION_SIZE;
let sourceBytes;
let capturedViews = 0;
let steps = 0;
let running = false;
let loading = false;
let baking = false;
let captureTurn = false;
let revision = 0;
let inFlight = false;
let refreshPending = false;
let lastSnapshot = -Infinity;
let viewFrame;
let lossHistory = [];
let lossStride = 1;
let highestLoss = 0;
let lastLoss;
let previewInFlight = false;
let previewTicket;
let previewRequested = false;
let previewReady = false;
let previewDuration = 0;
let previewReadRetries = 0;
let meshReadRetries = 0;

for (const [id, variant] of Object.entries(VARIANTS)) {
  const available = chainedExperiment ? isAttentionComparison(id) : id !== CHAINED_ATTENTION_VARIANT;
  if (available) variantSelect.append(new Option(variant.name, id));
}
variantSelect.value = startingVariant;
if (chainedExperiment) {
  const title = 'Neural LOD · Transformer attention';
  document.title = title + ' · Random research';
  get('experiment-title').textContent = title;
}
for (const size of HIDDEN_SIZES) hiddenSizeSelect.append(new Option(String(size), String(size)));
hiddenSizeSelect.value = String(hiddenSize);
for (const size of ATTENTION_SIZES) attentionSizeSelect.append(new Option(`${size} × ${size}`, String(size)));
attentionSizeSelect.value = String(attentionSize);

for (const [label, entries] of Object.entries(assetGroups)) {
  const group = document.createElement('optgroup');
  group.label = label;
  for (const model of entries) {
    assets.set(model.id, model);
    group.append(new Option(model.name, model.id));
  }
  asset.append(group);
}

function reportError(error) {
  const message = get('error');
  message.textContent = error.message ?? String(error);
  message.hidden = false;
}

function updateControls() {
  asset.disabled = !mesh || contextLost || loading || baking;
  for (const control of [yaw, elevation, size, auto, resolution]) control.disabled = !activeAsset || loading || contextLost;
  viewCount.disabled = !activeAsset || loading || baking || running || contextLost;
  const canConfigure = activeAsset && shader && !loading && !contextLost;
  variantSelect.disabled = !canConfigure || baking;
  hiddenSizeSelect.disabled = variantSelect.disabled;
  const variant = VARIANTS[variantSelect.value];
  attentionSizeSelect.disabled = !canConfigure || !variant.attention;
  trainButton.disabled = loading || (baking && !running) || !shader || contextLost;
  stepButton.disabled = trainButton.disabled || running || inFlight;
  resetButton.disabled = trainButton.disabled || baking || (!running && !steps && !inFlight);
  rate.disabled = dropout.disabled = loading || !shader || contextLost;
  trainButton.textContent = running ? 'Pause training' : steps ? 'Resume training' : 'Start training';
}

function drawPrediction() {
  const showMesh = auto.checked && (Number(size.value) >= 48 || !previewReady);
  lodMesh.hidden = !showMesh;
  prediction.hidden = showMesh || !previewReady;
  const empty = get('empty');
  empty.hidden = showMesh || previewReady;
  empty.textContent = steps ? 'Waiting for a prediction' : 'Train to see a prediction';
  get('prediction-caption').textContent = auto.checked
    ? (showMesh ? 'LOD output · mesh' : 'LOD output · neural')
    : 'Neural prediction';
  if (showMesh) {
    lodMesh.width = lodMesh.height = target.width;
    lodContext.drawImage(target, 0, 0);
  }
}

function drawMetrics(loss) {
  get('steps').textContent = formatter.format(steps);
  if (loss !== undefined || !steps) get('loss').textContent = loss?.toFixed(4) ?? '—';
}

function clearQuality() {
  previewRequested = false;
  previewReady = false;
  get('iou').textContent = get('psnr').textContent = '—';
  for (const metric of channelMetrics) metric.textContent = '—';
}

function measureQuality(pixels) {
  const size = prediction.width;
  const reference = targetContext.getImageData(0, 0, size, size).data;
  const { iou, psnr, rgbaMae } = measureRgba(reference, pixels, size);
  get('iou').textContent = iou === null ? '—' : `${(100 * iou).toFixed(1)}%`;
  get('psnr').textContent = Number.isFinite(psnr) ? `${psnr.toFixed(1)} dB` : '∞ dB';
  for (const [channel, metric] of channelMetrics.entries()) {
    metric.textContent = `${(100 * rgbaMae[channel]).toFixed(1)}%`;
  }
}

function renderNeuralView() {
  if (!steps || !view || contextLost) return;
  if (previewInFlight) {
    previewRequested = true;
    return;
  }
  const currentShader = shader;
  const camera = view;
  const size = target.width;
  const drawRevision = revision;
  const started = performance.now();
  const tileSize = Math.min(128, size);
  let x = 0, y = 0;
  previewRequested = false;
  function previewError(error) {
    previewInFlight = false;
    if (error instanceof WebGLPixelReadError && !contextLost && previewReadRetries++ < 2) {
      requestAnimationFrame(renderNeuralView);
    } else {
      stopTraining(error);
    }
  }
  try {
    previewInFlight = true;
    const ticket = previewTicket = {};
    let ready;
    function drawTile() {
      currentShader.draw(camera, size, [x, y, Math.min(tileSize, size - x), Math.min(tileSize, size - y)]);
      if (x + tileSize >= size && y + tileSize >= size) currentShader.queueRead();
      ready = currentShader.fence();
      requestAnimationFrame(finish);
    }
    function finish() {
      if (ticket !== previewTicket) return;
      try {
        if (!ready()) {
          requestAnimationFrame(finish);
          return;
        }
        if (shader === currentShader && revision === drawRevision && steps) {
          x += tileSize;
          if (x >= size) {
            x = 0;
            y += tileSize;
          }
          if (y < size) {
            drawTile();
            return;
          }
          previewDuration = performance.now() - started;
        }
        previewInFlight = false;
        if (steps && revision === drawRevision && shader === currentShader && camera === view && size === target.width) {
          measureQuality(currentShader.present());
          previewReady = true;
          drawPrediction();
          previewReadRetries = 0;
        }
        if (previewRequested) renderNeuralView();
      } catch (error) {
        previewError(error);
      }
    }
    drawTile();
  } catch (error) {
    previewError(error);
  }
}

function recordLosses(losses) {
  const firstBatch = steps - losses.length + 1;
  for (let index = 0; index < losses.length; index++) {
    const batch = firstBatch + index;
    const value = losses[index];
    highestLoss = Math.max(highestLoss, value);
    if ((batch - 1) % lossStride === 0) lossHistory.push({ batch, value });
    if (lossHistory.length === 2048) {
      lossStride *= 2;
      lossHistory = lossHistory.filter(point => (point.batch - 1) % lossStride === 0);
    }
  }
}

function drawLoss() {
  const width = chart.clientWidth;
  const height = chart.clientHeight;
  const scale = devicePixelRatio || 1;
  chart.width = Math.max(1, Math.round(width * scale));
  chart.height = Math.max(1, Math.round(height * scale));
  plot.setTransform(scale, 0, 0, scale, 0, 0);
  const latest = lastLoss;
  const left = 39;
  const right = width - 14;
  const top = 10;
  const bottom = height - 26;
  const maximum = Math.max(0.1, highestLoss) * 1.1;
  const x = batch => left + (batch - 1) * (right - left) / Math.max(1, steps - 1);
  const y = value => bottom - value * (bottom - top) / maximum;
  plot.strokeStyle = '#303342';
  plot.fillStyle = '#a8adbf';
  plot.font = '12px ui-monospace, monospace';
  for (const value of [0, maximum / 2, maximum]) {
    plot.beginPath();
    plot.moveTo(left, y(value));
    plot.lineTo(right, y(value));
    plot.stroke();
    plot.fillText(value.toFixed(2), 5, y(value) + 4);
  }
  if (steps > 1) plot.fillText('1', left, bottom + 16);
  plot.textAlign = 'right';
  plot.fillText(`${formatter.format(steps)} ${steps === 1 ? 'batch' : 'batches'}`, right, bottom + 16);
  plot.textAlign = 'left';
  chart.setAttribute('aria-label', latest === undefined ? 'Smoothed training loss by batch. No batches yet.'
    : `Smoothed training loss by batch. Batch ${steps}, loss ${latest.toFixed(4)}.`);
  if (latest === undefined) return;

  plot.strokeStyle = plot.fillStyle = '#c8ff83';
  plot.lineWidth = 1.5;
  plot.beginPath();
  plot.moveTo(x(lossHistory[0].batch), y(lossHistory[0].value));
  for (const point of lossHistory) plot.lineTo(x(point.batch), y(point.value));
  plot.lineTo(x(steps), y(latest));
  plot.stroke();
  plot.fillRect(x(steps) - 1.5, y(latest) - 1.5, 3, 3);
  plot.lineWidth = 1;
}

function resetLoss() {
  lossHistory = [];
  lossStride = 1;
  highestLoss = 0;
  lastLoss = undefined;
  drawLoss();
}

function inspectCenterRay() {
  layerInspector.setRay([0, 0, 0, ...view.direction]);
}

function describeVariant() {
  const variant = VARIANTS[variantSelect.value];
  get('variant-detail').textContent = `${variant.detail} Changing the network settings resets weights and keeps the captured views.`;
  const diagram = get('architecture');
  diagram.classList.toggle('without-attention', !variant.attention);
  diagram.classList.toggle('with-second-hidden', Boolean(variant.secondHidden));
  diagram.classList.toggle('with-input-skip-to-second', Boolean(variant.inputSkipToSecond));
  for (const id of ['architecture-attention', 'architecture-score-skip']) {
    get(id).hidden = !variant.attention;
  }
  const coordinates = COMPONENTS.length;
  const { count, size } = attentionShape(variant, attentionSize);
  attentionSizeSelect.value = String(size);
  get('attention-size-label').textContent = variant.projectedAttention ? 'Attention width' : 'Attention matrix';
  for (const option of attentionSizeSelect.options) {
    option.textContent = variant.projectedAttention ? option.value : option.value + ' × ' + option.value;
  }
  const matrixLabel = variant.projectedAttention ? size + ' channels · Learned Q, K, V and output' : size + ' × ' + size + ' weights';
  const heads = count > 1 ? count + ' heads · ' + matrixLabel + ' per head' : matrixLabel;
  get('attention-matrix-size').textContent = heads + ' · ' + coordinates + ' × ' + coordinates + ' ray scores';
  const valueMix = get('attention-value-mix');
  valueMix.hidden = !variant.scaledAttention;
  valueMix.lastElementChild.textContent = variant.projectedAttention ? 'Softmax scores × projected values' : 'Softmax scores × ray values';
  get('architecture-second-hidden').hidden = !variant.secondHidden;
  get('architecture-second-skip').hidden = !variant.secondHidden || !variant.fourier;
  const activationLabel = `Dense · ${ACTIVATION_NAME[variant.activation]}`;
  get('hidden-activation').textContent = activationLabel;
  get('second-hidden-activation').textContent = activationLabel;
  get('hidden-input').textContent = variant.raySkip ? `${hiddenSize} units · also receives the raw ray` : `${hiddenSize} hidden units`;
  get('second-hidden-input').textContent = `${hiddenSize} units · ${variant.inputSkipToSecond ? 'Encoded ray skip' : 'Fourier skip'}`;
  const inputSkip = get('architecture-input-skip');
  inputSkip.firstElementChild.textContent = variant.fourier ? 'Fourier' : 'Input';
  const skipLayer = variant.inputSkipToSecond ? 'second' : 'first';
  inputSkip.setAttribute('aria-label', `${variant.fourier ? 'Fourier ray features' : 'Encoded ray input'} skip to the ${skipLayer} hidden layer`);
  if (sourceBytes) {
    const count = shader.weightCount;
    const bytes = count * Float32Array.BYTES_PER_ELEMENT;
    get('weight-bytes').textContent = kib(bytes);
    get('size-ratio').textContent = `${(sourceBytes / bytes).toFixed(1)}×`;
  }
}

function submitBatch() {
  const { inputs, targets } = samples.batch();
  shader.model.step(inputs, targets, { dropoutRate: Number(dropout.value) / 100, measureLoss: true });
}

function scheduleTraining() {
  if (!running || contextLost || trainingFrame !== undefined) return;
  trainingFrame = requestAnimationFrame(() => {
    trainingFrame = undefined;
    if (!running || contextLost) return;
    try {
      if (!captureTurn && viewFrame === undefined && !previewInFlight && !inFlight && (!trainingFence || trainingFence())) {
        for (let i = 0; i < 2; i++) submitBatch();
        trainingFence = shader.model.fence();
        if (!steps) requestSnapshot();
      }
      scheduleTraining();
    } catch (error) {
      stopTraining(error);
    }
  });
}

function stopTraining(error) {
  running = false;
  inFlight = refreshPending = false;
  status.textContent = 'Training stopped.';
  reportError(error);
  updateControls();
}

function requestSnapshot() {
  if (!shader || contextLost) return;
  if (inFlight) {
    refreshPending = true;
    return;
  }
  inFlight = true;
  lastSnapshot = performance.now();
  const current = shader;
  const snapshotRevision = revision;
  function collect() {
    if (shader !== current || revision !== snapshotRevision || contextLost) return;
    try {
      if (previewInFlight) {
        requestAnimationFrame(collect);
        return;
      }
      if (trainingFence && !trainingFence()) {
        requestAnimationFrame(collect);
        return;
      }
      trainingFence = undefined;
      inFlight = false;
      const losses = current.model.drainLosses().map(batchLoss => {
        if (!Number.isFinite(batchLoss)) throw new Error('WebGL training produced a non-finite loss.');
        lastLoss = lastLoss === undefined ? batchLoss : lastLoss * 0.95 + batchLoss * 0.05;
        return lastLoss;
      });
      steps = current.model.stepCount;
      if (losses.length) {
        layerInspector.refreshWeights();
        inspectCenterRay();
        renderNeuralView();
        recordLosses(losses);
        drawLoss();
      }
      drawPrediction();
      drawMetrics(lastLoss);
      updateControls();
      if (refreshPending) {
        refreshPending = false;
        requestSnapshot();
      }
    } catch (error) {
      stopTraining(error);
    }
  }
  requestAnimationFrame(collect);
}

function resetModel() {
  shader.model.reset();
  samples.reset(rayEncoding);
  layerInspector.reset(VARIANTS[activeVariant], hiddenSize, attentionSize, shader.inspection);
  sendRate();
  sendDropout();
}

function drawView() {
  viewFrame = undefined;
  if (!activeAsset || loading || contextLost) return;
  try {
    if (previewInFlight || (trainingFence && !trainingFence())) {
      scheduleView();
      return;
    }
    get('yaw-value').textContent = `${yaw.value}°`;
    get('elevation-value').textContent = `${elevation.value}°`;
    view = orbitView(Number(yaw.value), Number(elevation.value));
    const pixels = Number(resolution.value);
    mesh.draw(targetContext, pixels, view.direction);
    meshReadRetries = 0;
    inspectCenterRay();
    renderNeuralView();
    drawPrediction();
  } catch (error) {
    if (error instanceof WebGLPixelReadError && !contextLost && meshReadRetries++ < 2) scheduleView();
    else stopTraining(error);
  }
}

function updateFootprint() {
  get('size-value').textContent = `${size.value} px`;
  const scale = Number(size.value) / Number(size.max);
  // Keep the input map full-size for ray selection at any simulated distance.
  for (const canvas of [target, prediction, lodMesh]) canvas.style.setProperty('--footprint', scale);
  drawPrediction();
}

function sendRate() {
  const value = 10 ** Number(rate.value);
  const display = Number(value.toPrecision(3)).toString();
  get('rate-value').textContent = display;
  rate.setAttribute('aria-valuetext', display);
  shader?.model.setLearningRate(value);
}

function sendDropout() {
  const percent = Number(dropout.value);
  const display = `${percent}%`;
  get('dropout-rate-value').textContent = display;
  dropout.setAttribute('aria-valuetext', display);
}

async function selectAsset(id) {
  if (loading || baking || contextLost) return;
  const model = assets.get(id);
  loading = true;
  running = false;
  updateControls();
  get('error').hidden = true;
  status.textContent = `Loading ${model.name}…`;
  try {
    const loaded = await mesh.load(model);
    mesh.activate(loaded.model);
    sourceBytes = loaded.bytes;
    get('mesh-bytes').textContent = kib(sourceBytes);
    describeVariant();
    activeAsset = asset.value = id;
    [yaw.value, elevation.value] = model.view;
    resetDataset();
    status.textContent = 'Drag either render to orbit.';
  } catch (error) {
    if (activeAsset) asset.value = activeAsset;
    status.textContent = 'Could not load the selected asset.';
    reportError(error);
  } finally {
    loading = false;
    updateControls();
    drawView();
    updateFootprint();
    logWebGLResources(mesh.gl, 'source mesh ready');
  }
}

function resetDataset() {
  samples.clear();
  running = inFlight = refreshPending = false;
  revision++;
  capturedViews = steps = 0;
  resetLoss();
  clearQuality();
  drawMetrics();
  get('views').textContent = `0 / ${viewCount.value}`;
  describeDataset();
  resetModel();
}

function describeDataset() {
  const candidates = formatter.format(rayGrid(CAPTURE_GRID).pixels.length * Number(viewCount.value));
  get('ray-count').textContent = `One ${CAPTURE_GRID} × ${CAPTURE_GRID} mesh render per camera angle. ${candidates} rays cross the proxy sphere, sampled ${RAYS_PER_BATCH} at a time. Changing the angle count clears training.`;
}

async function prepareViews(onReady) {
  const total = Number(viewCount.value);
  const captureRevision = revision;
  const initialViews = Math.min(12, total);
  if (capturedViews >= initialViews) onReady?.();
  if (capturedViews === total) return true;
  // Spread the first training views across elevations, then fill the gaps.
  const order = [];
  const stride = Math.ceil(total / initialViews);
  for (let offset = 0; offset < stride; offset++) {
    for (let index = offset; index < total; index += stride) order.push(index);
  }
  baking = true;
  updateControls();
  if (capturedViews < initialViews || !onReady) status.textContent = 'Rasterizing training views…';
  try {
    let readRetries = 0;
    while (capturedViews < total) {
      await nextFrame();
      captureTurn = true;
      while (revision === captureRevision && !contextLost &&
          (previewInFlight || viewFrame !== undefined || (trainingFence && !trainingFence()))) await nextFrame();
      if (contextLost || revision !== captureRevision || (onReady && !running)) return false;
      const sample = trainingView(order[capturedViews], total);
      try {
        mesh.draw(captureContext, CAPTURE_GRID, sample.direction);
      } catch (error) {
        if (!(error instanceof WebGLPixelReadError) || readRetries++ >= 2) throw error;
        continue;
      } finally {
        captureTurn = false;
      }
      readRetries = 0;
      const buffer = captureContext.getImageData(0, 0, CAPTURE_GRID, CAPTURE_GRID).data.buffer;
      samples.addView(buffer, sample);
      capturedViews++;
      get('views').textContent = `${capturedViews} / ${total}`;
      if (capturedViews === initialViews) onReady?.();
    }
    return true;
  } catch (error) {
    status.textContent = 'Could not capture training views.';
    reportError(error);
    return false;
  } finally {
    captureTurn = false;
    baking = false;
    updateControls();
  }
}

trainButton.addEventListener('click', async () => {
  if (running) {
    running = false;
    status.textContent = 'Training paused.';
    logWebGLResources(mesh.gl, 'training paused');
    requestSnapshot();
    updateControls();
    return;
  }
  get('error').hidden = true;
  running = true;
  const complete = await prepareViews(() => {
    scheduleTraining();
    status.textContent = capturedViews === Number(viewCount.value)
      ? 'Training on captured rays.' : 'Training on captured rays while rasterizing more views…';
    requestSnapshot();
  });
  if (complete && running) {
    status.textContent = 'Training on captured rays.';
  } else if (running) {
    running = false;
  }
  updateControls();
});

stepButton.addEventListener('click', async () => {
  if (!await prepareViews()) return;
  try {
    submitBatch();
    trainingFence = shader.model.fence();
    status.textContent = 'Single-batch training.';
    requestSnapshot();
    updateControls();
  } catch (error) {
    stopTraining(error);
  }
});

function resetTraining(message) {
  running = false;
  previewReadRetries = meshReadRetries = 0;
  steps = 0;
  revision++;
  resetLoss();
  clearQuality();
  inFlight = refreshPending = false;
  resetModel();
  status.textContent = message;
  drawPrediction();
  drawMetrics();
  updateControls();
}

resetButton.addEventListener('click', () => resetTraining('Weights reset.'));
function createPreview(variant, width, attentionWidth) {
  return createSharedAttentionPreview(mesh.gl, prediction, variant, width, attentionWidth, rayEncoding, maxRenderSize);
}

function updateArchitecture(variant, width, attentionWidth, message) {
  if (variant !== activeVariant || width !== hiddenSize || attentionWidth !== attentionSize) {
    try {
      const nextShader = createPreview(variant, width, attentionWidth);
      shader.dispose();
      trainingFence = undefined;
      shader = nextShader;
    } catch (error) {
      variantSelect.value = activeVariant;
      hiddenSizeSelect.value = String(hiddenSize);
      attentionSizeSelect.value = String(attentionSize);
      reportError(error);
      return;
    }
  }
  activeVariant = variant;
  hiddenSize = width;
  attentionSize = attentionWidth;
  get('error').hidden = true;
  describeVariant();
  resetTraining(message);
  logWebGLResources(mesh.gl, 'model ready');
}

variantSelect.addEventListener('change', () => {
  updateArchitecture(variantSelect.value, hiddenSize, attentionSize, 'Variant changed. Ready to train.');
});
hiddenSizeSelect.addEventListener('change', () => {
  updateArchitecture(activeVariant, Number(hiddenSizeSelect.value), attentionSize, 'Hidden width changed. Ready to train.');
});
attentionSizeSelect.addEventListener('change', () => {
  updateArchitecture(activeVariant, hiddenSize, Number(attentionSizeSelect.value), 'Attention matrix changed. Ready to train.');
});

asset.addEventListener('change', () => selectAsset(asset.value));
viewCount.addEventListener('change', () => {
  resetDataset();
  drawView();
  updateControls();
  status.textContent = 'Training views changed. Start training to capture the new set.';
});
function scheduleView() {
  if (viewFrame === undefined) viewFrame = requestAnimationFrame(drawView);
}
yaw.addEventListener('input', scheduleView);
elevation.addEventListener('input', scheduleView);
resolution.addEventListener('change', scheduleView);
size.addEventListener('input', updateFootprint);
auto.addEventListener('change', drawPrediction);
rate.addEventListener('input', sendRate);
dropout.addEventListener('input', sendDropout);

let drag;
for (const stage of document.querySelectorAll('.orbit-stage')) {
  stage.addEventListener('pointerdown', event => {
    if (yaw.disabled || !event.isPrimary || event.button !== 0) return;
    drag = { x: event.clientX, y: event.clientY, yaw: Number(yaw.value), elevation: Number(elevation.value) };
    stage.setPointerCapture(event.pointerId);
  });
  stage.addEventListener('pointermove', event => {
    if (!drag || !event.isPrimary) return;
    const angle = Math.round(drag.yaw - (event.clientX - drag.x) * 0.65);
    yaw.value = angle - 360 * Math.floor((angle + 180) / 360);
    elevation.value = drag.elevation + (event.clientY - drag.y) * 0.4;
    scheduleView();
  });
  stage.addEventListener('lostpointercapture', () => { drag = undefined; });
}

describeVariant();
describeDataset();
new ResizeObserver(drawLoss).observe(chart);
try {
  mesh = createMeshRenderer('Neural LOD shared mesh, prediction, and training', maxRenderSize);
  shader = createPreview(activeVariant, hiddenSize, attentionSize);
  mesh.gl.canvas.addEventListener('webglcontextlost', () => {
    contextLost = true;
    revision++;
    trainingFence = previewTicket = undefined;
    previewInFlight = previewRequested = false;
    stopTraining('WebGL context lost. The last rendered views are still available.');
  });
  mesh.gl.canvas.addEventListener('webglcontextrestored', () => {
    try {
      mesh.refreshEnvironment();
      shader = createPreview(activeVariant, hiddenSize, attentionSize);
      contextLost = false;
      get('error').hidden = true;
      resetTraining('WebGL restored. Ready to train from captured views.');
      drawView();
      logWebGLResources(mesh.gl, 'restored scene ready');
    } catch (error) {
      contextLost = true;
      stopTraining(error);
    }
  });
  selectAsset(asset.value);
  setInterval(() => {
    // Mesh capture and preview rendering share the GPU.
    const interval = Math.max(baking ? 2500 : 550, previewDuration * 3);
    if (running && !inFlight && performance.now() - lastSnapshot >= interval) requestSnapshot();
  }, 550);
  setInterval(() => {
    if (running && !contextLost) logWebGLResources(mesh.gl, 'training at batch ' + steps);
  }, 5000);
} catch (error) {
  status.textContent = 'The experiment needs WebGL 2 for the mesh and neural renders.';
  reportError(error);
}
