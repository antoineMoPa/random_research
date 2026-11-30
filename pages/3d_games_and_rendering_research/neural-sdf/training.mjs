import { logWebGLResources } from '../../../lib/webgl-context-log.mjs?v=3';
import {
  adam, addFrom, concatFrom, dense, flatten, glNeural, layerNorm, mse, rayBins, relu, rgbaLoss, selfAttention, sigmoid,
} from '../../../lib/shader-neural/dist/index.js?v=14';
import { createAppearancePass, createFieldPreview } from './preview.mjs?v=10';
import { createMeshRays, meshCamera } from './mesh-rays.mjs?v=2';
import {
  DEFAULT_PREVIEW_SIDE, DISTANCE_BAND, PREVIEW_SIDES, REFERENCE_SIDE,
  meshField, voxelCenter,
} from './field.mjs?v=5';

const batchSize = 64;
const holdoutSize = 256;
const bins = 16;
const width = 64;
const batch = makeBatch(batchSize, 3, 1);
const holdout = makeBatch(holdoutSize, 3, 1);
const colorBatch = makeBatch(batchSize, 6, 4);
const colorHoldout = makeBatch(holdoutSize, 6, 4);
const capturedRays = [];
let mesh, sourceMesh, colorModel, appearance, colorRandom;
let field, inside, outside, model, random, preview, volumes, currentVolume, volumeJob;
let running = false;
let batchInFlight = false;
let steps = 0;
let loss = 0;
let losses = [];
let rate = 0.002;
let nextPreview = 0;
let nextReport = 0;
let revision = 0;
let previewSide = DEFAULT_PREVIEW_SIDE;
let inspection = { depth: 0, activations: false, weights: false };
let view = { yaw: 139, pitch: 20, mode: 'color', depth: 0 };
let pausedPreview = false;
let stopped = false;
let hasSurface = false;
let currentSurface = false;
let framePending, frameNumber = 0;
let viewDirty = false;
let recovering = false;
let samplesReady = false;

function makeBatch(size, inputs, outputs) {
  return {
    inputs: { shape: [size, inputs], data: new Float32Array(size * inputs) },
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
  model = glNeural({ inputShape: [3] })
    .addLayer(rayBins({ bins })).save('coordinates')
    .addLayer(selfAttention({ heads: 1, headWidth: 8, bias: false }), { id: 'qkv', save: { scores: 'scores' } })
    .addLayer(addFrom('coordinates'))
    .addLayer(layerNorm({ affine: false, scale: 1 / Math.sqrt(bins) })).save('features')
    .addLayer(flatten())
    .addLayer(concatFrom('scores'))
    .addLayer(dense({ units: width }), { id: 'hidden1' }).addLayer(sigmoid()).save('hidden1')
    .addLayer(concatFrom('coordinates'))
    .addLayer(dense({ units: width }), { id: 'hidden2' }).addLayer(sigmoid()).save('hidden2')
    .addLayer(dense({ units: 1, zeroWeights: true }), { id: 'field' }).save('output')
    .compileGpu({ gl: preview.gl, loss: mse(), optimizer: adam({ learningRate: rate }), seed: 731565, batchCapacity: holdoutSize });
  const createVolume = model.compileVolumeSampler(`
    vec4 volumePixel(float values[1]) {
      return vec4(values[0], 0.0, 0.0, 1.0);
    }
  `, { format: 'r16f' });
  volumes = [createVolume(previewSide), createVolume(previewSide)];
  const evaluator = model.evaluator('surface');
  preview.setEvaluator(evaluator);
  colorModel = glNeural({ inputShape: [6] })
    .addLayer(rayBins({ bins: 12 })).save('coordinates')
    .addLayer(flatten())
    .addLayer(dense({ units: 48 }), { id: 'hidden1' }).addLayer(relu()).save('hidden1')
    .addLayer(dense({ units: 48 }), { id: 'hidden2' }).addLayer(relu()).save('hidden2')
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
  volumeJob = currentVolume = undefined;
  currentSurface = false;
  preview.reset();
  random = seededRandom(72);
  colorRandom = seededRandom(921);
  steps = 0;
  hasSurface = false;
  loss = 0;
  losses = [];
  nextPreview = nextReport = 0;
  logWebGLResources(preview.gl, 'weights reset');
}

function draw() {
  viewDirty = true;
  if (!model || framePending || recovering) return;
  const id = framePending = ++frameNumber;
  viewDirty = false;
  const activeRevision = revision;
  const side = currentVolume?.side ?? 0;
  const surface = currentSurface;
  preview.draw(view.yaw, view.pitch, view.mode, view.depth, mesh, colorModel.stepCount ? appearance : undefined);
  afterGpu(() => {
    if (activeRevision !== revision) {
      framePending = undefined;
      draw();
      return;
    }
    const { gl } = preview;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const bitmap = gl.canvas.transferToImageBitmap();
    self.postMessage({ type: 'frame', bitmap, side, surface, id }, [bitmap]);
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

function sampleDistance(x, y, z) {
  const position = [x, y, z].map(value => Math.max(0, Math.min(REFERENCE_SIDE - 1, (value + 1) * REFERENCE_SIDE / 2 - 0.5)));
  const [a, b, c] = position.map(value => Math.min(REFERENCE_SIDE - 2, Math.floor(value)));
  const u = position[0] - a, v = position[1] - b, w = position[2] - c;
  const origin = a + REFERENCE_SIDE * (b + REFERENCE_SIDE * c);
  let distance = 0;
  for (let dz = 0; dz < 2; dz++) {
    for (let dy = 0; dy < 2; dy++) {
      for (let dx = 0; dx < 2; dx++) {
        const i = origin + dx + REFERENCE_SIDE * (dy + REFERENCE_SIDE * dz);
        const weight = (dx ? u : 1 - u) * (dy ? v : 1 - v) * (dz ? w : 1 - w);
        distance += weight * field[i];
      }
    }
  }
  return Math.max(-DISTANCE_BAND, Math.min(DISTANCE_BAND, distance));
}

function samplePoints({ inputs, targets }, rng) {
  for (let i = 0; i < targets.shape[0]; i++) {
    const candidates = i % 4 === 3 ? null : i % 2 === 0 ? inside : outside;
    const point = candidates && candidates[Math.floor(rng() * candidates.length)];
    const start = i * 3;
    for (const [axis, stride] of [1, REFERENCE_SIDE, REFERENCE_SIDE ** 2].entries()) {
      inputs.data[start + axis] = point === null ? rng() * 2 - 1
        : voxelCenter(Math.floor(point / stride) % REFERENCE_SIDE, REFERENCE_SIDE) + (rng() * 2 - 1) / REFERENCE_SIDE;
    }
    targets.data[i] = sampleDistance(inputs.data[start], inputs.data[start + 1], inputs.data[start + 2]);
  }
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
  samplePoints(batch, random);
  model.step(batch.inputs, batch.targets, { measureLoss });
  sampleRays(colorBatch, capturedRays, colorRandom);
  colorModel.step(colorBatch.inputs, colorBatch.targets);
}

function publishLayers() {
  if (!model || (!inspection.activations && !inspection.weights)) return;
  const activations = inspection.activations
    ? model.inspect({ shape: [1, 3], data: Float32Array.of(0, 0, inspection.depth) }) : undefined;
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

function rebuildVolume() {
  const surface = hasSurface;
  // Rebuild in the spare volume while the previous preview stays visible.
  const volume = currentVolume === volumes[0] ? volumes[1] : volumes[0];
  volume.refresh(previewSide);
  const job = volumeJob = {};
  const { side } = volume;
  // Keep roughly the same number of samples in flight at each resolution.
  const slicesPerPass = Math.max(1, Math.floor(4 * DEFAULT_PREVIEW_SIDE ** 2 / side ** 2));
  let slice = 0;
  const started = performance.now();
  function renderSlices() {
    if (volumeJob !== job) return;
    const end = Math.min(side, slice + slicesPerPass);
    for (; slice < end; slice++) volume.drawSlice(slice);
    afterGpu(() => {
      if (volumeJob !== job) return;
      if (slice < side) {
        renderSlices();
        return;
      }
      currentVolume = volume;
      currentSurface = surface;
      volumeJob = undefined;
      preview.setLearned(volume);
      draw();
      nextPreview = performance.now() + Math.max(1600, performance.now() - started);
      logWebGLResources(preview.gl, 'preview ' + side + '³ ready');
    });
  }
  renderSlices();
}

function run({ single = false } = {}) {
  if (!model || batchInFlight || (!running && !single)) return;
  batchInFlight = true;
  const count = single ? 1 : 3;
  const activeRevision = revision;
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
    if (single || pausedPreview || ((hasSurface || view.mode === 'slice') && !volumeJob && now >= nextPreview)) rebuildVolume();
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
  volumeJob = undefined;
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
  if (samplesReady) mesh.disposeCapture();
  else {
    field = meshField(sourceMesh.triangles);
    inside = [];
    outside = [];
    for (let i = 0; i < field.length; i++) {
      const distance = field[i];
      if (Math.abs(distance) > 0.085) continue;
      (distance < 0 ? inside : outside).push(i);
    }
    if (!inside.length || !outside.length) throw new Error('The mesh field is missing interior or exterior samples.');
    const totalViews = 24;
    const validationRays = [];
    capturedRays.length = 0;
    try {
      for (let i = 0; i < totalViews; i++) {
        const capture = mesh.capture(meshCamera(i, totalViews));
        if (capture.hits.length) (i % 6 === 3 ? validationRays : capturedRays).push(capture);
      }
    } finally {
      mesh.disposeCapture();
    }
    if (!capturedRays.length || !validationRays.length) throw new Error('The mesh renderer did not return enough ray hits.');
    samplePoints(holdout, seededRandom(5159));
    sampleRays(colorHoldout, validationRays, seededRandom(6701));
    samplesReady = true;
  }
  createModel();
  preview.setReference(field);
  draw();
  self.postMessage({ type: 'ready', restored, weightCount: model.weightCount + colorModel.weightCount });
  publishLayers();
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
          rebuildVolume();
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
      case 'rate':
        rate = data.value;
        model?.setLearningRate(rate);
        colorModel?.setLearningRate(rate);
        break;
      case 'resolution':
        if (PREVIEW_SIDES.includes(data.side) && data.side !== previewSide) {
          previewSide = data.side;
          if (steps) rebuildVolume();
        }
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
