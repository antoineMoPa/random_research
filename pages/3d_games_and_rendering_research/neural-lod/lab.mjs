import { assetGroups } from './assets.mjs';
import { createShaderPreview } from './gpu-preview.mjs';
import { createMeshRenderer } from './mesh.mjs';
import { DEFAULT_VARIANT, VARIANTS, weightCount } from './network.mjs';
import { CAPTURE_GRID, COMPONENTS, RAYS_PER_BATCH, orbitView, rayGrid } from './rays.mjs';

const get = id => document.getElementById(id);
const asset = get('asset');
const target = get('target');
const prediction = get('prediction');
const lodMesh = get('lod-mesh');
const resolution = get('resolution');
const viewCount = get('view-count');
const variantSelect = get('variant');
const yaw = get('yaw');
const elevation = get('elevation');
const size = get('size');
const auto = get('auto');
const rate = get('rate');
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
const nextFrame = () => new Promise(resolve => requestAnimationFrame(resolve));
const kib = bytes => `${(bytes / 1024).toFixed(1)} KiB`;

let mesh, shader, worker, activeAsset, view;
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

for (const [id, variant] of Object.entries(VARIANTS)) variantSelect.append(new Option(variant.name, id));
variantSelect.value = DEFAULT_VARIANT;

for (const [label, entries] of Object.entries(assetGroups)) {
  const group = document.createElement('optgroup');
  group.label = label;
  for (const model of entries) {
    assets.set(model.id, model);
    group.append(new Option(model.name, model.id));
  }
  asset.append(group);
}

const attention = get('attention');
const scoreCells = [];
for (let row = -1; row < COMPONENTS.length; row++) {
  for (let column = -1; column < COMPONENTS.length; column++) {
    const header = row < 0 || column < 0;
    const cell = document.createElement(header ? 'div' : 'span');
    if (header) cell.textContent = COMPONENTS[row < 0 ? column : row] ?? '';
    else scoreCells.push(cell);
    attention.append(cell);
  }
}

function drawAttention(scores) {
  const limit = scores ? Math.max(1e-6, ...Array.from(scores, Math.abs)) : 1;
  for (const [index, cell] of scoreCells.entries()) {
    const value = scores?.[index] ?? 0;
    const strength = Math.round(Math.abs(value) / limit * 100);
    const hue = value >= 0 ? '#c8ff83' : '#ad8bfb';
    cell.style.background = `color-mix(in srgb, ${hue} ${strength}%, #252837)`;
    cell.title = `${COMPONENTS[Math.floor(index / COMPONENTS.length)]} × ${COMPONENTS[index % COMPONENTS.length]}: ${value.toFixed(4)}`;
  }
  attention.setAttribute('aria-label', scores
    ? `Attention scores for the center ray, query rows by key columns: ${Array.from(scores, value => value.toFixed(3)).join(', ')}`
    : 'Attention scores start at zero');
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
  trainButton.disabled = loading || baking || !worker;
  stepButton.disabled = trainButton.disabled || running;
  resetButton.disabled = trainButton.disabled || (!running && !steps && !inFlight);
  rate.disabled = loading || !worker;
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
}

function measureQuality() {
  const size = prediction.width;
  const reference = targetContext.getImageData(0, 0, size, size).data;
  const result = shader.readPixels();
  const { pixels } = rayGrid(size);
  let union = 0, overlap = 0, squaredError = 0;
  for (const index of pixels) {
    const targetPixel = index * 4;
    const renderedPixel = ((size - 1 - Math.floor(index / size)) * size + index % size) * 4;
    const expected = reference[targetPixel + 3], predicted = result[renderedPixel + 3];
    union += expected >= 128 || predicted >= 128;
    overlap += expected >= 128 && predicted >= 128;
    squaredError += ((expected - predicted) / 255) ** 2;
    for (let channel = 0; channel < 3; channel++) {
      const error = (reference[targetPixel + channel] * expected - result[renderedPixel + channel] * predicted) / (255 * 255);
      squaredError += error ** 2;
    }
  }
  get('iou').textContent = union ? `${(100 * overlap / union).toFixed(1)}%` : '—';
  const meanSquare = squaredError / (4 * pixels.length);
  get('psnr').textContent = meanSquare > 0 ? `${(-10 * Math.log10(meanSquare)).toFixed(1)} dB` : '∞ dB';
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
  if (!steps || !VARIANTS[variantSelect.value].attention) return;
  const { direction } = view;
  drawAttention(shader.inspect([...direction.map(value => -value), ...direction]));
}

function describeVariant() {
  const variant = VARIANTS[variantSelect.value];
  get('variant-detail').textContent = `${variant.detail} Switching variants resets weights and keeps the captured views.`;
  const diagram = get('architecture');
  diagram.classList.toggle('without-attention', !variant.attention);
  diagram.classList.toggle('with-second-hidden', Boolean(variant.secondHidden));
  for (const id of ['attention-figure', 'architecture-attention', 'architecture-score-skip']) {
    get(id).hidden = !variant.attention;
  }
  get('architecture-second-hidden').hidden = !variant.secondHidden;
  get('architecture-second-skip').hidden = !variant.secondHidden;
  get('hidden-activation').textContent = variant.sigmoid ? 'Dense · Sigmoid' : 'Dense · ReLU';
  get('hidden-input').textContent = variant.raySkip ? '128 units · also receives the raw ray' : '128 hidden units';
  const inputSkip = get('architecture-input-skip');
  inputSkip.firstElementChild.textContent = variant.fourier ? 'Fourier' : 'Input';
  inputSkip.setAttribute('aria-label', `${variant.fourier ? 'Fourier ray features' : 'Encoded ray input'} skip to the 128-unit hidden layer`);
  if (sourceBytes) {
    const bytes = weightCount(variant) * Float32Array.BYTES_PER_ELEMENT;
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

function initWorker() {
  const current = new Worker(new URL('./training.mjs', import.meta.url), { type: 'module' });
  current.onmessage = ({ data }) => {
    if (worker !== current) return;
    inFlight = false;
    if (data.revision === revision) {
      steps = data.steps;
      if (data.weights) {
        shader.upload(data.weights, VARIANTS[variantSelect.value]);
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
  worker.postMessage({ type: 'reset', variant: variantSelect.value });
  sendRate();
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
  get('rate-value').textContent = Number(rate.value).toFixed(4);
  worker?.postMessage({ type: 'rate', value: Number(rate.value) });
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
  drawAttention();
  drawMetrics();
  get('views').textContent = `0 / ${viewCount.value}`;
  describeDataset();
  initWorker();
}

function describeDataset() {
  const candidates = formatter.format(rayGrid(CAPTURE_GRID).pixels.length * Number(viewCount.value));
  get('ray-count').textContent = `One ${CAPTURE_GRID} × ${CAPTURE_GRID} mesh render per camera angle. ${candidates} sphere-entry rays available, sampled ${RAYS_PER_BATCH} at a time. Changing the angle count clears training.`;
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
      const azimuth = (index * 137.50776405003785) % 360;
      const altitude = Math.asin(1 - 2 * (index + 0.5) / total) * 180 / Math.PI;
      const sample = orbitView(azimuth, altitude);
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
  worker.postMessage({ type: 'reset', variant: variantSelect.value });
  status.textContent = message;
  drawPrediction();
  drawMetrics();
  drawAttention();
  updateControls();
}

resetButton.addEventListener('click', () => resetTraining('Weights reset.'));
variantSelect.addEventListener('change', () => {
  describeVariant();
  resetTraining('Variant changed. Ready to train.');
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

drawAttention();
describeVariant();
describeDataset();
new ResizeObserver(drawLoss).observe(chart);
try {
  shader = createShaderPreview(prediction);
  mesh = createMeshRenderer();
  selectAsset(asset.value);
  setInterval(() => { if (running && !inFlight) requestSnapshot(); }, 550);
} catch (error) {
  status.textContent = 'The experiment needs WebGL 2 for the mesh and neural renders.';
  reportError(error);
}
