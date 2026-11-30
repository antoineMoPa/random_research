import { reportWebGLContextEvent } from '../../../lib/webgl-context-log.mjs?v=3';
import { loadMesh } from './mesh.mjs?v=4';
import { createLayerImages, createLossGraph } from './diagnostics.mjs?v=5';
import {
  ATTENTION_WIDTHS, DEFAULT_ATTENTION_WIDTH, HIDDEN_WIDTHS, DEFAULT_HIDDEN_WIDTH, ACTIVATION_NAMES, DEFAULT_ACTIVATION,
} from './settings.mjs?v=2';

const get = id => document.getElementById(id);
const canvas = get('fields');
const train = get('train');
const step = get('step');
const reset = get('reset');
const attentionWidth = get('attention-width');
const hiddenWidth = get('hidden-width');
const activation = get('activation');
const rate = get('rate');
const mode = get('mode');
const depth = get('depth');
const yaw = get('yaw');
const pitch = get('pitch');
const status = get('status');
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
let renderedField = false;
let sourceBytes = 0;

function showArchitecture(settings) {
  attentionWidth.value = String(settings.attentionWidth);
  hiddenWidth.value = String(settings.hiddenWidth);
  activation.value = settings.activation;
  get('attention-architecture').textContent = `One head, width ${settings.attentionWidth}, with a residual`;
  for (const prefix of ['field', 'appearance']) {
    get(prefix + '-hidden-title').textContent = 'Dense + ' + ACTIVATION_NAMES[settings.activation];
    get(prefix + '-hidden-size').textContent = settings.hiddenWidth + ' units';
  }
}

for (const width of ATTENTION_WIDTHS) attentionWidth.append(new Option(width, width));
for (const width of HIDDEN_WIDTHS) hiddenWidth.append(new Option(width, width));
for (const [value, name] of Object.entries(ACTIVATION_NAMES)) activation.append(new Option(name, value));
showArchitecture({ attentionWidth: DEFAULT_ATTENTION_WIDTH, hiddenWidth: DEFAULT_HIDDEN_WIDTH, activation: DEFAULT_ACTIVATION });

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
  attentionWidth.disabled = hiddenWidth.disabled = activation.disabled = !ready || pending || running;
  rate.disabled = !ready;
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
  get('reference-label').textContent = slice ? 'Depth-derived reference slice' : 'Source mesh';
  get('orbit').hidden = slice;
  get('slice-settings').hidden = !slice;
  get('depth-value').textContent = Number(depth.value).toFixed(2);
  showPreviewStatus();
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

function showPreviewStatus() {
  empty.hidden = renderedField;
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

function changeArchitecture() {
  ready = false;
  status.textContent = 'Rebuilding the networks…';
  worker.postMessage({
    type: 'architecture', attentionWidth: Number(attentionWidth.value), hiddenWidth: Number(hiddenWidth.value), activation: activation.value,
  });
  updateControls();
}
for (const control of [attentionWidth, hiddenWidth, activation]) control.addEventListener('change', changeArchitecture);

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
  showPreviewStatus();
  worker = new Worker(new URL('./training.mjs?v=18', import.meta.url), { type: 'module' });
  worker.postMessage({ type: 'canvas', width: canvas.width, height: canvas.height });
  scheduleDraw();
  worker.onerror = event => report(event.message || 'Could not start the training worker.');
  worker.onmessage = ({ data }) => {
    if (reportWebGLContextEvent(data)) return;
    switch (data.type) {
      case 'ready':
        ready = true;
        showArchitecture(data);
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
        showPreviewStatus();
        lossGraph.record(data);
        if (pending) status.textContent = 'Single batch complete.';
        break;
      case 'frame':
        display.transferFromImageBitmap(data.bitmap);
        renderedField = data.learned;
        showPreviewStatus();
        worker.postMessage({ type: 'frameShown', id: data.id });
        return;
      case 'layers':
        if (data.activations && data.depth === Number(depth.value)) layers.activations(data.activations);
        if (data.weights) layers.weights(data.weights);
        return;
      case 'reset':
      case 'architecture':
        if (data.type === 'architecture') {
          ready = true;
          showArchitecture(data);
          showModelSize(data.weightCount);
        }
        lossGraph.reset();
        showMetrics();
        renderedField = false;
        showPreviewStatus();
        status.textContent = data.type === 'architecture' ? 'Network settings changed. Ready to train.' : 'Weights reset.';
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
  status.textContent = 'Capturing initial mesh depth views…';
  worker.postMessage({ type: 'mesh', triangles, normals, triangleColors }, [triangles.buffer, normals.buffer, triangleColors.buffer]);
} catch (error) {
  worker?.terminate();
  report(error);
}
