import { logWebGLResources } from '../../../lib/webgl-context-log.mjs?v=3';
import {
  adam, addFrom, dense, flatten, glNeural, mse, relu, rgbaLoss, selfAttention, sigmoid, softmax,
} from '../../../lib/shader-neural/dist/index.js?v=15';
import { createAppearancePass, createFieldPreview } from './preview.mjs?v=12';
import { createMeshRays, meshCamera, orbitCamera } from './mesh-rays.mjs?v=3';
import {
  ATTENTION_WIDTHS, DEFAULT_ATTENTION_WIDTH, HIDDEN_WIDTHS, DEFAULT_HIDDEN_WIDTH, ACTIVATION_NAMES, DEFAULT_ACTIVATION,
} from './settings.mjs?v=2';
import { referenceSlice, samplePoints } from './field.mjs?v=7';

const batchSize = 64;
const holdoutSize = 256;
const ACTIVATIONS = { relu, sigmoid, softmax };
let hiddenWidth = DEFAULT_HIDDEN_WIDTH;
let activation = DEFAULT_ACTIVATION;
const batch = makeBatch(batchSize, [3, 1], 1);
const holdout = makeBatch(holdoutSize, [3, 1], 1);
const colorBatch = makeBatch(batchSize, [6], 4);
const colorHoldout = makeBatch(holdoutSize, [6], 4);
const capturedRays = [];
const capturePoolSize = 24;
const batchesPerCapture = 12;
const angleRandom = seededRandom(127519);
let validationRays;
let referenceDepth;
let mesh, sourceMesh, colorModel, appearance, colorRandom;
let model, random, preview;
let running = false;
let batchInFlight = false;
let steps = 0;
let nextCapture = 0;
let loss = 0;
let losses = [];
let rate = 0.002;
let nextPreview = 0;
let nextReport = 0;
let revision = 0;
let attentionWidth = DEFAULT_ATTENTION_WIDTH;
let inspection = { depth: 0, activations: false, weights: false };
let view = { yaw: 139, pitch: 20, mode: 'color', depth: 0 };
let pausedPreview = false;
let stopped = false;
let hasSurface = false;
let framePending, frameNumber = 0;
let viewDirty = false;
let recovering = false;

function makeBatch(size, inputShape, outputs) {
  return {
    inputs: { shape: [size, ...inputShape], data: new Float32Array(size * inputShape.reduce((a, b) => a * b, 1)) },
    targets: { shape: [size, outputs], data: new Float32Array(size * outputs) },
  };
}

function seededRandom(seed) {
  let state = seed;
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function createModel() {
  model = glNeural({ inputShape: [3, 1] }).save('coordinates')
    .addLayer(dense({ units: 8 }), { id: 'position' }).addLayer(relu()).save('position')
    .addLayer(selfAttention({ heads: 1, headWidth: attentionWidth, bias: false }), { id: 'qkv' })
    .addLayer(addFrom('position')).save('features')
    .addLayer(flatten())
    .addLayer(dense({ units: hiddenWidth }), { id: 'hidden1' }).addLayer(ACTIVATIONS[activation]()).save('hidden1')
    .addLayer(dense({ units: 1, zeroWeights: true }), { id: 'field' }).save('output')
    .compileGpu({ gl: preview.gl, loss: mse(), optimizer: adam({ learningRate: rate }), seed: 731565, batchCapacity: holdoutSize });
  const evaluator = model.evaluator('surface');
  preview.setEvaluator(evaluator);
  colorModel = glNeural({ inputShape: [6] }).save('coordinates')
    .addLayer(dense({ units: hiddenWidth }), { id: 'hidden1' }).addLayer(ACTIVATIONS[activation]()).save('hidden1')
    .addLayer(dense({ units: 4 }), { id: 'field' }).addLayer(sigmoid()).save('output')
    .compileGpu({ gl: preview.gl, loss: rgbaLoss(), optimizer: adam({ learningRate: rate }), seed: 98251,
      batchCapacity: holdoutSize });
  appearance = createAppearancePass(colorModel, evaluator);
  reset();
}

function reset() {
  running = pausedPreview = batchInFlight = false;
  revision++;
  model.reset();
  colorModel.reset();
  random = seededRandom(72);
  colorRandom = seededRandom(921);
  steps = 0;
  hasSurface = false;
  loss = 0;
  losses = [];
  nextCapture = nextPreview = nextReport = 0;
  logWebGLResources(preview.gl, 'weights reset');
}

function publishModel(type, restored = false) {
  self.postMessage({ type, restored, attentionWidth, hiddenWidth, activation, weightCount: model.weightCount + colorModel.weightCount });
  publishLayers();
}

function draw() {
  viewDirty = true;
  if (!model || framePending || recovering) return;
  const id = framePending = ++frameNumber;
  viewDirty = false;
  const activeRevision = revision;
  const slice = view.mode === 'slice';
  const learned = model.stepCount > 0 && (slice || hasSurface);
  const weights = learned ? model.evaluatorWeights() : undefined;
  const started = performance.now();
  if (slice && referenceDepth !== view.depth) {
    preview.setReferenceSlice(referenceSlice(validationRays, view.depth));
    referenceDepth = view.depth;
  }
  preview.draw(view.yaw, view.pitch, view.mode, view.depth, mesh, weights, appearance);
  afterGpu(() => {
    if (activeRevision !== revision) {
      framePending = undefined;
      draw();
      return;
    }
    const { gl } = preview;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const bitmap = gl.canvas.transferToImageBitmap();
    nextPreview = performance.now() + Math.max(1600, performance.now() - started);
    self.postMessage({ type: 'frame', bitmap, learned, id }, [bitmap]);
  });
}

function afterGpu(callback) {
  const source = preview;
  const ready = model.fence();
  function poll() {
    if (preview !== source || recovering || stopped) return;
    try {
      if (!ready()) setTimeout(poll, 0);
      else callback();
    } catch (error) {
      fail(error);
    }
  }
  setTimeout(poll, 0);
}

function captureTrainingView() {
  const yaw = angleRandom() * 360;
  const pitch = Math.asin(2 * angleRandom() - 1) * 180 / Math.PI;
  const capture = mesh.capture(orbitCamera(yaw, pitch));
  if (!capture.hits.length) return;
  if (capturedRays.length === capturePoolSize) capturedRays.shift();
  capturedRays.push(capture);
}

function sampleRays({ inputs, targets }, captures, rng) {
  for (let i = 0; i < targets.shape[0]; i++) {
    const capture = captures[Math.floor(rng() * captures.length)];
    const pixel = capture.hits[Math.floor(rng() * capture.hits.length)];
    for (let axis = 0; axis < 3; axis++) {
      inputs.data[i * 6 + axis] = capture.positions[pixel + axis];
      inputs.data[i * 6 + axis + 3] = capture.direction[axis];
    }
    for (let channel = 0; channel < 4; channel++) targets.data[i * 4 + channel] = capture.rgba[pixel + channel] / 255;
  }
}

function trainBatch(measureLoss) {
  samplePoints(batch, capturedRays, random);
  model.step(batch.inputs, batch.targets, { measureLoss });
  sampleRays(colorBatch, capturedRays, colorRandom);
  colorModel.step(colorBatch.inputs, colorBatch.targets);
}

function publishLayers() {
  if (!model || (!inspection.activations && !inspection.weights)) return;
  const activations = inspection.activations
    ? model.inspect({ shape: [1, 3, 1], data: Float32Array.of(0, 0, inspection.depth) }) : undefined;
  if (activations) {
    const colorTap = colorModel.inspect({ shape: [1, 6], data: colorHoldout.inputs.data.subarray(0, 6) });
    for (const [name, tensor] of Object.entries(colorTap)) activations['color-' + name] = tensor;
  }
  const weights = inspection.weights ? [
    ...model.snapshot().parameters,
    ...colorModel.snapshot().parameters.map(parameter => ({ ...parameter, name: 'color-' + parameter.name })),
  ] : undefined;
  self.postMessage({ type: 'layers', activations, weights, depth: inspection.depth });
}

function publish() {
  const estimate = model.predict(holdout.inputs).data;
  hasSurface = estimate.some(distance => distance < 0) && estimate.some(distance => distance > 0);
  const colors = colorModel.predict(colorHoldout.inputs).data;
  let distanceError = 0, colorError = 0, alphaError = 0;
  for (let i = 0; i < estimate.length; i++) {
    distanceError += Math.abs(estimate[i] - holdout.targets.data[i]);
    const offset = i * 4;
    for (let channel = 0; channel < 3; channel++) {
      colorError += Math.abs(colors[offset + channel] - colorHoldout.targets.data[offset + channel]);
    }
    alphaError += Math.abs(colors[offset + 3] - colorHoldout.targets.data[offset + 3]);
  }
  self.postMessage({
    type: 'progress', steps, loss, history: losses, mae: distanceError / holdoutSize,
    colorMae: colorError / (holdoutSize * 3), alphaMae: alphaError / holdoutSize,
  });
  losses = [];
  publishLayers();
}

function run({ single = false } = {}) {
  if (!model || batchInFlight || (!running && !single)) return;
  batchInFlight = true;
  const count = single ? 1 : 3;
  const activeRevision = revision;
  if (model.stepCount >= nextCapture) {
    captureTrainingView();
    nextCapture = model.stepCount + batchesPerCapture;
  }
  for (let i = 0; i < count; i++) trainBatch(i === count - 1);
  afterGpu(() => {
    if (revision !== activeRevision) return;
    batchInFlight = false;
    steps = model.stepCount;
    const currentLoss = model.readLoss();
    if (!Number.isFinite(currentLoss)) throw new Error('WebGL training produced a non-finite loss.');
    loss = steps <= count ? currentLoss : loss * 0.92 + currentLoss * 0.08;
    losses.push({ batch: steps, value: loss });
    const now = performance.now();
    if (single || !running || now >= nextReport) {
      publish();
      nextReport = now + (hasSurface ? 800 : 250);
    }
    if (single || pausedPreview || (!framePending && now >= nextPreview && (hasSurface || view.mode === 'slice'))) draw();
    pausedPreview = false;
    if (running) setTimeout(run, 0);
  });
}

function fail(error) {
  if (preview?.gl.isContextLost()) {
    suspendContext();
    return;
  }
  stopped = true;
  running = false;
  self.postMessage({ type: 'error', message: error instanceof Error ? error.message : String(error) });
}

function suspendContext() {
  if (recovering) return;
  recovering = true;
  running = false;
  framePending = undefined;
  revision++;
  self.postMessage({ type: 'lost' });
}

function initializeScene(restored = false) {
  mesh = createMeshRays(preview.gl, sourceMesh);
  if (!validationRays) {
    const heldOutViews = 8;
    const captures = Array.from({ length: heldOutViews }, (_, i) => mesh.capture(meshCamera(i, heldOutViews)))
      .filter(capture => capture.hits.length);
    if (!captures.length) throw new Error('The mesh renderer did not return held-out ray hits.');
    samplePoints(holdout, captures, seededRandom(5159));
    sampleRays(colorHoldout, captures, seededRandom(6701));
    validationRays = captures;
  }
  if (!capturedRays.length) {
    for (let i = 0; i < 8; i++) captureTrainingView();
    if (!capturedRays.length) throw new Error('The mesh renderer did not return training ray hits.');
  }
  referenceDepth = undefined;
  createModel();
  draw();
  publishModel('ready', restored);
}

function restoreContext(canvas) {
  try {
    model?.dispose();
    colorModel?.dispose();
    preview = createFieldPreview(canvas);
    recovering = false;
    if (!sourceMesh) return;
    initializeScene(true);
  } catch (error) {
    fail(error);
  }
}

self.onmessage = ({ data }) => {
  if (stopped) return;
  if (data.type === 'mesh') sourceMesh = data;
  if (recovering && data.type !== 'view') return;
  try {
    switch (data.type) {
      case 'canvas': {
        const canvas = new OffscreenCanvas(data.width, data.height);
        preview = createFieldPreview(canvas);
        canvas.addEventListener('webglcontextlost', event => {
          event.preventDefault();
          suspendContext();
        });
        canvas.addEventListener('webglcontextrestored', () => restoreContext(canvas));
        break;
      }
      case 'frameShown':
        if (framePending !== data.id) break;
        framePending = undefined;
        if (viewDirty) draw();
        break;
      case 'view':
        view = data;
        draw();
        break;
      case 'mesh':
        initializeScene();
        break;
      case 'play':
        running = true;
        run();
        break;
      case 'pause':
        running = false;
        pausedPreview = batchInFlight;
        if (steps && !batchInFlight) {
          publish();
          draw();
        }
        break;
      case 'step':
        run({ single: true });
        break;
      case 'reset':
        reset();
        draw();
        self.postMessage({ type: 'reset' });
        publishLayers();
        break;
      case 'architecture':
        if (!ATTENTION_WIDTHS.includes(data.attentionWidth) || !HIDDEN_WIDTHS.includes(data.hiddenWidth)
          || !Object.hasOwn(ACTIVATION_NAMES, data.activation)) throw new Error('Unsupported network settings.');
        attentionWidth = data.attentionWidth;
        hiddenWidth = data.hiddenWidth;
        activation = data.activation;
        model.dispose();
        colorModel.dispose();
        createModel();
        draw();
        publishModel('architecture');
        break;
      case 'rate':
        rate = data.value;
        model?.setLearningRate(rate);
        colorModel?.setLearningRate(rate);
        break;
      case 'inspect':
        inspection = data;
        publishLayers();
        break;
    }
  } catch (error) {
    fail(error);
  }
};
