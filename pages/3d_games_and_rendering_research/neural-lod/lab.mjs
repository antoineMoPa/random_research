import { assetGroups } from './assets.mjs?v=10';
import { createShaderPreview } from './gpu-preview.mjs?v=10';
import { createLayerInspector } from './layer-images.mjs?v=10';
import { createMeshRenderer } from './mesh.mjs?v=10';
import { measureRgba } from './quality.mjs?v=10';
import {
  ACTIVATION_NAME, ATTENTION_SIZES, CHAINED_ATTENTION_VARIANT, DEFAULT_ATTENTION_SIZE,
  DEFAULT_HIDDEN_SIZE, DEFAULT_VARIANT, FIXED_ATTENTION_SIZE, HIDDEN_SIZES, TRANSFORMER_ATTENTION_VARIANT, VARIANTS, attentionShape, weightCount,
} from './network.mjs?v=10';
import { CAPTURE_GRID, COMPONENTS, RAY_ENCODING, RAYS_PER_BATCH, orbitView, rayGrid, trainingView } from './rays.mjs?v=10';

const get = id => document.getElementById(id);
const asset = get('asset');
const target = get('target');
const prediction = get('prediction');
const lodMesh = get('lod-mesh');
const resolution = get('resolution');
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
const targetContext = target.getContext('2d');
const lodContext = lodMesh.getContext('2d');
const capture = new OffscreenCanvas(CAPTURE_GRID, CAPTURE_GRID);
const captureContext = capture.getContext('2d', { willReadFrequently: true });
const assets = new Map();
const formatter = new Intl.NumberFormat();
const rayEncoding = RAY_ENCODING.VIEW_PLANE;
const chainedExperiment = new URLSearchParams(location.search).get('experiment') === CHAINED_ATTENTION_VARIANT;
const startingVariant = chainedExperiment ? TRANSFORMER_ATTENTION_VARIANT : DEFAULT_VARIANT;
const nextFrame = () => new Promise(resolve => requestAnimationFrame(resolve));
const kib = bytes => `${(bytes / 1024).toFixed(1)} KiB`;
const channelMetrics = ['r', 'g', 'b', 'a'].map(channel => get(`mae-${channel}`));
const layerInspector = createLayerInspector(get('activation-images'), get('weight-images'));

let mesh, shader, worker, activeAsset, view;
let hiddenSize = DEFAULT_HIDDEN_SIZE;
let attentionSize = VARIANTS[startingVariant].defaultAttentionSize ?? DEFAULT_ATTENTION_SIZE;
let sourceBytes;
let capturedViews = 0;
let steps = 0;
let running = false;
let loading = false;
let baking = false;
let revision = 0;
let inFlight = false;
let refreshPending = false;
let viewFrame;
let lossHistory = [];
let lossStride = 1;
let highestLoss = 0;
let lastLoss;
let qualityTimer;

for (const [id, variant] of Object.entries(VARIANTS)) {
  const comparisonVariant = id === CHAINED_ATTENTION_VARIANT || id === TRANSFORMER_ATTENTION_VARIANT;
  if (comparisonVariant === chainedExperiment) variantSelect.append(new Option(variant.name, id));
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
const smallMatrixOption = new Option('8 × 8', String(FIXED_ATTENTION_SIZE));
attentionSizeSelect.prepend(smallMatrixOption);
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
  asset.disabled = !mesh || loading || baking;
  for (const control of [yaw, elevation, size, auto, resolution]) control.disabled = !activeAsset || loading;
  viewCount.disabled = !activeAsset || loading || baking || running;
  variantSelect.disabled = !activeAsset || !worker || loading || baking;
  hiddenSizeSelect.disabled = variantSelect.disabled;
  const variant = VARIANTS[variantSelect.value];
  attentionSizeSelect.disabled = variantSelect.disabled || !variant.attention || Boolean(variant.fixedAttention);
  trainButton.disabled = loading || baking || !worker;
  stepButton.disabled = trainButton.disabled || running;
  resetButton.disabled = trainButton.disabled || (!running && !steps && !inFlight);
  rate.disabled = dropout.disabled = loading || !worker;
  trainButton.textContent = running ? 'Pause training' : steps ? 'Resume training' : 'Start training';
}

function drawPrediction() {
  const showMesh = auto.checked && (Number(size.value) >= 48 || !steps);
  lodMesh.hidden = !showMesh;
  prediction.hidden = showMesh || !steps;
  get('empty').hidden = showMesh || Boolean(steps);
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
  clearTimeout(qualityTimer);
  get('iou').textContent = get('psnr').textContent = '—';
  for (const metric of channelMetrics) metric.textContent = '—';
}

function measureQuality() {
  const size = prediction.width;
  const reference = targetContext.getImageData(0, 0, size, size).data;
  const { iou, psnr, rgbaMae } = measureRgba(reference, shader.readPixels(), size);
  get('iou').textContent = iou === null ? '—' : `${(100 * iou).toFixed(1)}%`;
  get('psnr').textContent = Number.isFinite(psnr) ? `${psnr.toFixed(1)} dB` : '∞ dB';
  for (const [channel, metric] of channelMetrics.entries()) {
    metric.textContent = `${(100 * rgbaMae[channel]).toFixed(1)}%`;
  }
}

function renderNeuralView() {
  if (!steps) return;
  shader.draw(view, target.width);
  clearTimeout(qualityTimer);
  qualityTimer = setTimeout(measureQuality, 180);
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
  smallMatrixOption.hidden = !chainedExperiment && !variant.fixedAttention;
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
    const bytes = weightCount(variant, hiddenSize, attentionSize) * Float32Array.BYTES_PER_ELEMENT;
    get('weight-bytes').textContent = kib(bytes);
    get('size-ratio').textContent = `${(sourceBytes / bytes).toFixed(1)}×`;
  }
}

function requestSnapshot() {
  if (inFlight) {
    refreshPending = true;
    return;
  }
  inFlight = true;
  worker.postMessage({ type: 'snapshot', revision });
}

function resetWorkerModel() {
  layerInspector.reset(VARIANTS[variantSelect.value], hiddenSize, attentionSize);
  worker.postMessage({ type: 'reset', variant: variantSelect.value, hiddenSize, attentionSize, rayEncoding });
}

function initWorker() {
  const current = new Worker(new URL('./training.mjs?v=10', import.meta.url), { type: 'module' });
  current.onmessage = ({ data }) => {
    if (worker !== current) return;
    inFlight = false;
    if (data.revision === revision) {
      steps = data.steps;
      if (data.weights) {
        shader.upload(data.weights, VARIANTS[variantSelect.value]);
        layerInspector.setWeights(data.weights);
        renderNeuralView();
        inspectCenterRay();
      }
      drawPrediction();
      drawMetrics(data.loss);
      if (data.losses.length) {
        recordLosses(data.losses);
        lastLoss = data.loss;
        drawLoss();
      }
    }
    updateControls();
    if (refreshPending) {
      refreshPending = false;
      requestSnapshot();
    }
  };
  current.onerror = event => {
    if (worker !== current) return;
    current.terminate();
    worker = undefined;
    running = false;
    inFlight = refreshPending = false;
    status.textContent = 'Training stopped.';
    reportError(event.message || 'Could not start the training worker.');
    updateControls();
  };
  worker = current;
  inFlight = refreshPending = false;
  resetWorkerModel();
  sendRate();
  sendDropout();
}

function drawView() {
  viewFrame = undefined;
  if (!activeAsset || loading) return;
  get('yaw-value').textContent = `${yaw.value}°`;
  get('elevation-value').textContent = `${elevation.value}°`;
  view = orbitView(Number(yaw.value), Number(elevation.value));
  const pixels = Number(resolution.value);
  if (target.width !== pixels) target.width = target.height = pixels;
  mesh.draw(targetContext, target.width, view.direction);
  inspectCenterRay();
  renderNeuralView();
  drawPrediction();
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
  worker?.postMessage({ type: 'rate', value });
}

function sendDropout() {
  const percent = Number(dropout.value);
  const display = `${percent}%`;
  get('dropout-rate-value').textContent = display;
  dropout.setAttribute('aria-valuetext', display);
  worker?.postMessage({ type: 'dropout', value: percent / 100 });
}

async function selectAsset(id) {
  if (loading || baking) return;
  const model = assets.get(id);
  loading = true;
  running = false;
  worker?.postMessage({ type: 'pause' });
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
  }
}

function resetDataset() {
  worker?.terminate();
  worker = undefined;
  capturedViews = steps = 0;
  resetLoss();
  clearQuality();
  drawMetrics();
  get('views').textContent = `0 / ${viewCount.value}`;
  describeDataset();
  initWorker();
}

function describeDataset() {
  const candidates = formatter.format(rayGrid(CAPTURE_GRID).pixels.length * Number(viewCount.value));
  get('ray-count').textContent = `One ${CAPTURE_GRID} × ${CAPTURE_GRID} mesh render per camera angle. ${candidates} rays cross the proxy sphere, sampled ${RAYS_PER_BATCH} at a time. Changing the angle count clears training.`;
}

async function prepareViews() {
  const total = Number(viewCount.value);
  if (capturedViews === total) return true;
  baking = true;
  updateControls();
  status.textContent = 'Rasterizing training views…';
  try {
    for (let index = capturedViews; index < total; index++) {
      if (index % 3 === 0) await nextFrame();
      if (!worker) return false;
      const sample = trainingView(index, total);
      mesh.draw(captureContext, CAPTURE_GRID, sample.direction);
      const buffer = captureContext.getImageData(0, 0, CAPTURE_GRID, CAPTURE_GRID).data.buffer;
      worker.postMessage({ type: 'addView', view: sample, buffer }, [buffer]);
      capturedViews = index + 1;
      get('views').textContent = `${capturedViews} / ${total}`;
    }
    return true;
  } catch (error) {
    status.textContent = 'Could not capture training views.';
    reportError(error);
    return false;
  } finally {
    baking = false;
    updateControls();
  }
}

trainButton.addEventListener('click', async () => {
  if (running) {
    running = false;
    worker.postMessage({ type: 'pause' });
    status.textContent = 'Training paused.';
  } else {
    if (!await prepareViews()) return;
    running = true;
    worker.postMessage({ type: 'play' });
    status.textContent = 'Training on captured rays.';
  }
  requestSnapshot();
  updateControls();
});

stepButton.addEventListener('click', async () => {
  if (!await prepareViews()) return;
  worker.postMessage({ type: 'step' });
  status.textContent = 'Single-batch training.';
  requestSnapshot();
  updateControls();
});

function resetTraining(message) {
  running = false;
  steps = 0;
  revision++;
  resetLoss();
  clearQuality();
  refreshPending = false;
  resetWorkerModel();
  status.textContent = message;
  drawPrediction();
  drawMetrics();
  updateControls();
}

resetButton.addEventListener('click', () => resetTraining('Weights reset.'));
variantSelect.addEventListener('change', () => {
  describeVariant();
  resetTraining('Variant changed. Ready to train.');
});
hiddenSizeSelect.addEventListener('change', () => {
  const width = Number(hiddenSizeSelect.value);
  try {
    const nextShader = createShaderPreview(prediction, width, rayEncoding);
    shader.dispose();
    shader = nextShader;
  } catch (error) {
    hiddenSizeSelect.value = String(hiddenSize);
    reportError(error);
    return;
  }
  hiddenSize = width;
  get('error').hidden = true;
  describeVariant();
  resetTraining('Hidden width changed. Ready to train.');
});
attentionSizeSelect.addEventListener('change', () => {
  attentionSize = Number(attentionSizeSelect.value);
  describeVariant();
  resetTraining('Attention matrix changed. Ready to train.');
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
  shader = createShaderPreview(prediction, hiddenSize, rayEncoding);
  mesh = createMeshRenderer();
  selectAsset(asset.value);
  setInterval(() => { if (running && !inFlight) requestSnapshot(); }, 550);
} catch (error) {
  status.textContent = 'The experiment needs WebGL 2 for the mesh and neural renders.';
  reportError(error);
}
