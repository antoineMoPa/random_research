import { readModelFile, writeModelFile, MAX_MODEL_FILE_BYTES } from './model-file.mjs?v=1';
import { createTraining } from './training.mjs?v=33';
import { assetGroups } from './assets.mjs';
import { createLayerImages, createLossGraph } from './diagnostics.mjs?v=9';
import {
  ATTENTION_HEADS, DEFAULT_ATTENTION_HEADS, ATTENTION_WIDTHS, DEFAULT_ATTENTION_WIDTH,
  HIDDEN_WIDTHS, DEFAULT_HIDDEN_WIDTH, ACTIVATION_NAMES, DEFAULT_ACTIVATION, NETWORK_VARIANTS, DEFAULT_NETWORK_VARIANT, DEFAULT_LEARNING_RATE,
  DENSE_LAYER_COUNTS, DEFAULT_DENSE_LAYERS,
  PREVIEW_SIDES, DEFAULT_PREVIEW_SIDE,
} from './settings.mjs?v=7';

const get = id => document.getElementById(id);
const canvas = get('fields');
const train = get('train');
const step = get('step');
const reset = get('reset');
const exportWeights = get('export-weights');
const importWeights = get('import-weights');
const weightsFile = get('weights-file');
const weightsStatus = get('weights-status');
let importedWeights = false;
const networkVariant = get('network-variant');
const attentionHeads = get('attention-heads');
const attentionWidth = get('attention-width');
const hiddenWidth = get('hidden-width');
const denseLayers = get('dense-layers');
const activation = get('activation');
const rate = get('rate');
const assetSelect = get('asset');
const size = get('size');
const auto = get('auto');
const previewResolution = get('preview-resolution');
const yaw = get('yaw');
const pitch = get('pitch');
const status = get('status');
const empty = get('empty');
const activationDetails = get('activation-images');
const weightDetails = get('weight-images');
const lossGraph = createLossGraph(get('loss-chart'));
const layers = createLayerImages(activationDetails, weightDetails);
let training, frame;
let ready = false;
let running = false;
let pending = false;
let steps = 0;
let renderedField = false;
let sourceBytes = 0;

function showArchitecture(settings) {
  networkVariant.value = settings.variant;
  get('second-attention').hidden = settings.variant !== 'chained';
  get('second-layernorm').hidden = settings.variant !== 'chained';
  const attentionDescription = `${settings.attentionHeads} ${settings.attentionHeads === 1 ? 'head' : 'parallel heads'} × ${settings.attentionWidth} features; residual output 8 features`;
  get('second-attention-architecture').textContent = attentionDescription;
  attentionHeads.value = String(settings.attentionHeads);
  attentionWidth.value = String(settings.attentionWidth);
  const maximum = settings.maxTextureSize ?? Infinity;
  for (const option of attentionHeads.options) option.disabled = 5 * Number(option.value) * settings.attentionWidth > maximum;
  for (const option of attentionWidth.options) option.disabled = 5 * settings.attentionHeads * Number(option.value) > maximum;
  hiddenWidth.value = String(settings.hiddenWidth);
  denseLayers.value = String(settings.denseLayers);
  activation.value = settings.activation;
  get('attention-architecture').textContent = attentionDescription;
  get('field-hidden').hidden = settings.hiddenWidth === 0;
  get('field-hidden-title').textContent = settings.denseLayers + ' × Dense + ' + ACTIVATION_NAMES[settings.activation];
  get('field-hidden-size').textContent = settings.hiddenWidth + ' units per layer';
}

for (const [value, name] of Object.entries(NETWORK_VARIANTS)) networkVariant.append(new Option(name, value));
for (const heads of ATTENTION_HEADS) attentionHeads.append(new Option(heads, heads));
for (const width of ATTENTION_WIDTHS) attentionWidth.append(new Option(width, width));
for (const width of HIDDEN_WIDTHS) hiddenWidth.append(new Option(width === 0 ? 'None' : width, width));
for (const count of DENSE_LAYER_COUNTS) denseLayers.append(new Option(count, count));
for (const [value, name] of Object.entries(ACTIVATION_NAMES)) activation.append(new Option(name, value));
for (const side of PREVIEW_SIDES) previewResolution.append(new Option(side + ' × ' + side, side));
previewResolution.value = String(DEFAULT_PREVIEW_SIDE);
rate.value = String(Math.log10(DEFAULT_LEARNING_RATE));
get('rate-value').value = Number(DEFAULT_LEARNING_RATE.toPrecision(3));
showArchitecture({ variant: DEFAULT_NETWORK_VARIANT, attentionHeads: DEFAULT_ATTENTION_HEADS, attentionWidth: DEFAULT_ATTENTION_WIDTH, hiddenWidth: DEFAULT_HIDDEN_WIDTH, denseLayers: DEFAULT_DENSE_LAYERS, activation: DEFAULT_ACTIVATION });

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
  assetSelect.disabled = !ready || pending || running;
  exportWeights.disabled = !ready || pending || running;
  importWeights.disabled = !ready || pending || running;
  step.disabled = !ready || pending || running;
  reset.disabled = !ready || pending || running || (steps === 0 && !importedWeights);
  networkVariant.disabled = attentionHeads.disabled = attentionWidth.disabled = hiddenWidth.disabled = activation.disabled = !ready || pending || running;
  activation.disabled ||= Number(hiddenWidth.value) === 0;
  denseLayers.disabled = activation.disabled;
  rate.disabled = !ready;
  previewResolution.disabled = !ready;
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
  get('size-value').value = size.value + ' px';
  showPreviewStatus();
  training?.setView({ yaw: Number(yaw.value), pitch: Number(pitch.value), size: Number(size.value), auto: auto.checked });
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
  empty.textContent = steps ? 'Waiting for the neural prediction' : 'Train to see the neural prediction';
}

for (const control of [size, auto, yaw, pitch]) control.addEventListener('input', scheduleDraw);
function changePreviewSettings() {
  training?.setPreviewSettings({ side: Number(previewResolution.value) });
  updateControls();
}
previewResolution.addEventListener('change', changePreviewSettings);
function requestLayers() {
  training?.inspect({ activations: activationDetails.open, weights: weightDetails.open,
  });
}

activationDetails.addEventListener('toggle', requestLayers);
weightDetails.addEventListener('toggle', requestLayers);
rate.addEventListener('input', () => {
  const learningRate = 10 ** Number(rate.value);
  get('rate-value').value = Number(learningRate.toPrecision(3));
  training?.setLearningRate(learningRate);
});

train.addEventListener('click', () => {
  running = !running;
  status.textContent = running ? 'Training on camera rays…' : 'Training paused.';
  if (running) training.play();
  else training.pause();
  updateControls();
});

step.addEventListener('click', () => {
  pending = true;
  status.textContent = 'Training one batch…';
  updateControls();
  training.step();
});

reset.addEventListener('click', () => {
  pending = true;
  training.reset();
  updateControls();
});

exportWeights.addEventListener('click', () => {
  try {
    const { architecture, snapshot } = training.exportWeights();
    const contents = writeModelFile(architecture, snapshot);
    const url = URL.createObjectURL(new Blob([contents], { type: 'application/json' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = assetSelect.value + '-neural-lod-2-weights.json';
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    weightsStatus.textContent = 'Weights exported.';
  } catch (error) {
    weightsStatus.textContent = 'Export failed: ' + error.message;
  }
});
importWeights.addEventListener('click', () => weightsFile.click());
weightsFile.addEventListener('change', async () => {
  const file = weightsFile.files[0];
  if (!file) return;
  pending = true;
  updateControls();
  weightsStatus.textContent = 'Reading weights…';
  try {
    if (file.size > MAX_MODEL_FILE_BYTES) throw new Error('Choose a weights file smaller than 80 MiB.');
    const saved = readModelFile(await file.text());
    if (!ready) throw new Error('The model is not ready. Try importing again when it is ready.');
    training.importWeights(saved);
    weightsStatus.textContent = 'Weights imported. Ready to preview or resume training.';
  } catch (error) {
    weightsStatus.textContent = 'Import failed: ' + error.message;
  } finally {
    weightsFile.value = '';
    pending = false;
    updateControls();
  }
});

function changeArchitecture() {
  ready = false;
  status.textContent = 'Rebuilding the network…';
  training.setArchitecture({ variant: networkVariant.value, attentionHeads: Number(attentionHeads.value), attentionWidth: Number(attentionWidth.value), hiddenWidth: Number(hiddenWidth.value), denseLayers: Number(denseLayers.value), activation: activation.value,
  });
  updateControls();
}
for (const control of [networkVariant, attentionHeads, attentionWidth, hiddenWidth, denseLayers, activation]) control.addEventListener('change', changeArchitecture);

let drag;
canvas.addEventListener('pointerdown', event => {
  if (event.button !== 0 || !event.isPrimary) return;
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

function handleModel(data) {
  importedWeights = data.type === 'import';
  running = Boolean(data.running);
  layers.reset();
  if (data.type !== 'import') weightsStatus.textContent = '';
  if (data.type === 'ready' || data.type === 'architecture' || data.type === 'import') {
    ready = true;
    showArchitecture(data);
    sourceBytes = data.sourceBytes;
    showModelSize(data.weightCount);
  }
  if (data.type !== 'ready' || data.restored) {
    lossGraph.reset();
    showMetrics();
    renderedField = false;
    showPreviewStatus();
  }
  if (data.type === 'ready') {
    running = data.running;
    status.textContent = data.restored
      ? running ? 'WebGL restored. Training restarted with fresh weights.' : 'WebGL restored. Ready to train with fresh weights.'
      : '';
  } else {
    status.textContent = data.type === 'import' ? 'Weights imported. Batch count and optimizer reset.' : data.type === 'architecture' ? 'Network settings changed.' : 'Weights reset.';
  }
  pending = false;
  updateControls();
}

const assets = new Map();
for (const [group, entries] of Object.entries(assetGroups)) {
  const options = document.createElement('optgroup');
  options.label = group;
  for (const asset of entries) {
    assets.set(asset.id, asset);
    options.append(new Option(asset.name, asset.id));
  }
  assetSelect.append(options);
}
assetSelect.addEventListener('change', () => {
  ready = false;
  renderedField = false;
  steps = 0;
  const asset = assets.get(assetSelect.value);
  yaw.value = asset.view[0]; pitch.value = asset.view[1];
  lossGraph.reset(); showMetrics(); layers.reset();
  updateControls();
  training.setAsset(asset);
});

try {
  showPreviewStatus();
  training = createTraining(canvas, {
    onModel: handleModel,
    onStage(message) { status.textContent = message; },
    onVisibilityChange(hidden) {
      if (!ready) return;
      if (running) status.textContent = hidden ? 'Training suspended while the page is hidden. It will resume when visible.' : 'Training on camera rays…';
      else if (pending) status.textContent = hidden ? 'Waiting for the page to become visible…' : 'Training one batch…';
    },
    onContextLost() {
      ready = running = pending = false;
      status.textContent = 'WebGL context lost. Waiting for the browser to restore it.';
      updateControls();
    },
    onProgress(data) {
      showMetrics(data);
      showPreviewStatus();
      lossGraph.record(data);
      if (pending) status.textContent = 'Single batch complete.';
      pending = false;
      updateControls();
    },
    onDraw(learned) {
      renderedField = learned;
      showPreviewStatus();
    },
    onPreview(data) {
      const shown = data.useMesh ? 'Source mesh selected by Auto LOD (48 px or larger)'
        : data.side ? `${data.side} × ${data.side} · batch ${data.batch.toLocaleString()}` : 'No neural preview yet';
      get('preview-status').textContent = shown + '.';
      get('iou').value = data.iou === undefined ? '—' : (data.iou * 100).toFixed(1) + '%';
      get('psnr').value = data.psnr === undefined ? '—' : data.psnr.toFixed(1) + ' dB';
    },
    onLayers(data) {
      if (data.activations) layers.activations(data.activations);
      if (data.weights) layers.weights(data.weights);
    },
    onError: report,
  });
  scheduleDraw();
  await training.setAsset(assets.get(assetSelect.value));
} catch (error) {
  report(error);
}

window.addEventListener('pagehide', event => { if (!event.persisted) training?.dispose(); });
