import { reportWebGLContextEvent } from '../../../lib/webgl-context-log.mjs?v=3';
import { loadMesh } from './mesh.mjs?v=4';
import { createLayerImages, createLossGraph } from './diagnostics.mjs?v=3';

const get = id => document.getElementById(id);
const canvas = get('fields');
const train = get('train');
const step = get('step');
const reset = get('reset');
const rate = get('rate');
const mode = get('mode');
const depth = get('depth');
const yaw = get('yaw');
const pitch = get('pitch');
const status = get('status');
const resolution = get('surface-resolution');
const shownResolution = get('shown-resolution');
const empty = get('empty');
const activationDetails = get('activation-images');
const weightDetails = get('weight-images');
const lossGraph = createLossGraph(get('loss-chart'));
const layers = createLayerImages(activationDetails, weightDetails);
let worker, frame;
let ready = false;
let running = false;
let pending = false;
let steps = 0;
let requestedSide = Number(resolution.value);
let renderedSide = 0;
let renderedSurface = false;
let sourceBytes = 0;

function sizeLabel(bytes) {
  return bytes >= 1024 ** 2 ? `${(bytes / 1024 ** 2).toFixed(2)} MiB` : `${(bytes / 1024).toFixed(1)} KiB`;
}

function showModelSize(weightCount) {
  const weightBytes = weightCount * Float32Array.BYTES_PER_ELEMENT;
  get('model-parameters').value = weightCount.toLocaleString();
  get('model-weights').value = sizeLabel(weightBytes);
  get('model-source-size').value = sizeLabel(sourceBytes);
  get('model-size-ratio').value = `${(sourceBytes / weightBytes).toFixed(1)}×`;
}

function updateControls() {
  train.disabled = !ready || pending;
  step.disabled = !ready || pending || running;
  reset.disabled = !ready || pending || running || steps === 0;
  rate.disabled = resolution.disabled = !ready;
  train.textContent = running ? 'Pause training' : steps ? 'Resume training' : 'Start training';
}

function report(error) {
  ready = running = pending = false;
  status.textContent = 'The experiment stopped.';
  get('error').textContent = error.message ?? String(error);
  get('error').hidden = false;
  updateControls();
}

function draw() {
  frame = undefined;
  const slice = mode.value === 'slice';
  get('reference-label').textContent = slice ? 'Reference field (128³)' : 'Source mesh';
  get('orbit').hidden = slice;
  get('slice-settings').hidden = !slice;
  get('depth-value').textContent = Number(depth.value).toFixed(2);
  showResolution();
  worker?.postMessage({ type: 'view', yaw: Number(yaw.value), pitch: Number(pitch.value),
    mode: mode.value, depth: Number(depth.value) });
}

function scheduleDraw() {
  frame ??= requestAnimationFrame(draw);
}

function showMetrics(data) {
  steps = data?.steps ?? 0;
  get('batches').value = steps.toLocaleString();
  get('loss').value = data ? data.loss.toFixed(5) : '—';
  get('error-mae').value = data ? data.mae.toFixed(4) : '—';
  get('color-mae').value = data ? (data.colorMae * 100).toFixed(1) + '%' : '—';
  get('alpha-mae').value = data ? (data.alphaMae * 100).toFixed(1) + '%' : '—';
}

function showResolution() {
  shownResolution.hidden = renderedSide === 0;
  shownResolution.value = renderedSide ? `(${renderedSide}³)` : '';
  empty.hidden = mode.value === 'slice' ? renderedSide !== 0 : renderedSurface;
  empty.textContent = steps ? 'Waiting for a learned zero surface' : 'Train to see the learned field';
}

for (const control of [mode, depth, yaw, pitch]) control.addEventListener('input', scheduleDraw);
function requestLayers() {
  worker?.postMessage({
    type: 'inspect', depth: Number(depth.value), activations: activationDetails.open, weights: weightDetails.open,
  });
}

depth.addEventListener('change', requestLayers);
activationDetails.addEventListener('toggle', requestLayers);
weightDetails.addEventListener('toggle', requestLayers);
function requestResolution() {
  const side = Number(resolution.value);
  if (side === requestedSide) return;
  requestedSide = side;
  showResolution();
  worker?.postMessage({ type: 'resolution', side });
}
resolution.addEventListener('input', requestResolution);
resolution.addEventListener('change', requestResolution);
rate.addEventListener('input', () => {
  const learningRate = 10 ** Number(rate.value);
  get('rate-value').value = Number(learningRate.toPrecision(3));
  worker?.postMessage({ type: 'rate', value: learningRate });
});

train.addEventListener('click', () => {
  running = !running;
  status.textContent = running ? 'Training on 3D points…' : 'Training paused.';
  worker.postMessage({ type: running ? 'play' : 'pause' });
  updateControls();
});

step.addEventListener('click', () => {
  pending = true;
  status.textContent = 'Training one batch…';
  worker.postMessage({ type: 'step' });
  updateControls();
});

reset.addEventListener('click', () => {
  pending = true;
  worker.postMessage({ type: 'reset' });
  updateControls();
});

let drag;
canvas.addEventListener('pointerdown', event => {
  if (mode.value === 'slice' || event.button !== 0 || !event.isPrimary) return;
  drag = { x: event.clientX, y: event.clientY, yaw: Number(yaw.value), pitch: Number(pitch.value) };
  canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener('pointermove', event => {
  if (!drag || !event.isPrimary) return;
  const angle = drag.yaw - (event.clientX - drag.x) * 0.6;
  yaw.value = Math.round(((angle + 180) % 360 + 360) % 360 - 180);
  pitch.value = Math.round(drag.pitch + (event.clientY - drag.y) * 0.45);
  scheduleDraw();
});
canvas.addEventListener('lostpointercapture', () => { drag = undefined; });

try {
  const display = canvas.getContext('bitmaprenderer');
  if (!display) throw new Error('This browser cannot display the WebGL worker frames.');
  showResolution();
  worker = new Worker(new URL('./training.mjs?v=14', import.meta.url), { type: 'module' });
  worker.postMessage({ type: 'canvas', width: canvas.width, height: canvas.height });
  scheduleDraw();
  worker.onerror = event => report(event.message || 'Could not start the training worker.');
  worker.onmessage = ({ data }) => {
    if (reportWebGLContextEvent(data)) return;
    switch (data.type) {
      case 'ready':
        ready = true;
        showModelSize(data.weightCount);
        if (data.restored) {
          lossGraph.reset();
          showMetrics();
          status.textContent = 'WebGL restored. Ready to train with fresh weights.';
        } else {
          status.textContent = 'Ready to train.';
        }
        break;
      case 'lost':
        ready = running = false;
        status.textContent = 'WebGL context lost. Waiting for the browser to restore it.';
        break;
      case 'progress':
        showMetrics(data);
        showResolution();
        lossGraph.record(data);
        if (pending) status.textContent = 'Single batch complete.';
        break;
      case 'frame':
        display.transferFromImageBitmap(data.bitmap);
        renderedSide = data.side;
        renderedSurface = data.surface;
        showResolution();
        worker.postMessage({ type: 'frameShown', id: data.id });
        return;
      case 'layers':
        if (data.activations && data.depth === Number(depth.value)) layers.activations(data.activations);
        if (data.weights) layers.weights(data.weights);
        return;
      case 'reset':
        lossGraph.reset();
        showMetrics();
        renderedSide = 0;
        renderedSurface = false;
        showResolution();
        status.textContent = 'Weights reset.';
        break;
      case 'error':
        worker.terminate();
        report(data.message);
        return;
    }
    pending = false;
    updateControls();
  };
  const { triangles, normals, triangleColors, sourceBytes: fileBytes } = await loadMesh();
  sourceBytes = fileBytes;
  status.textContent = 'Preparing distance samples and reference rays…';
  worker.postMessage({ type: 'mesh', triangles, normals, triangleColors }, [triangles.buffer, normals.buffer, triangleColors.buffer]);
} catch (error) {
  worker?.terminate();
  report(error);
}
