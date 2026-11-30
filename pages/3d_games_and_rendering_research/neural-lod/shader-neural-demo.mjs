import { trackWebGLContext } from '../../../lib/webgl-context-log.mjs?v=3';
import {
  adam, concatFrom, dense, flatten, glNeural, rayBins, rgbaLoss, sigmoid, transformer,
} from '../../../lib/shader-neural/dist/index.js?v=6';
import { assetGroups } from './assets.mjs?v=10';
import { createMeshRenderer } from './mesh.mjs?v=13';
import { FRAME_RADIUS, RAYS_PER_BATCH, orbitView, rayGrid, trainingView, writeViewPlaneRay } from './rays.mjs?v=10';

const get = id => document.getElementById(id);
const target = get('target');
const prediction = get('prediction');
const yaw = get('yaw');
const pitch = get('pitch');
const rate = get('rate');
const trainButton = get('train');
const stepButton = get('step');
const resetButton = get('reset');
const status = get('status');
const errorMessage = get('error');
const renderSize = prediction.width;
const targetContext = target.getContext('2d');
const gl = trackWebGLContext(prediction.getContext('webgl2', {
  alpha: true, premultipliedAlpha: false, preserveDrawingBuffer: true,
}), 'Transformer block preview');
const captures = [];
const inputs = { shape: [RAYS_PER_BATCH, 6], data: new Float32Array(RAYS_PER_BATCH * 6) };
const targets = { shape: [RAYS_PER_BATCH, 4], data: new Float32Array(RAYS_PER_BATCH * 4) };
let mesh, model, preview;
let running = false;
let pending = false;
let ready = false;
let frame;
let batches = 0;

function report(error) {
  running = false;
  errorMessage.textContent = String(error.message ?? error);
  errorMessage.hidden = false;
  updateControls();
}

function updateControls() {
  trainButton.textContent = running ? 'Pause training' : batches ? 'Resume training' : 'Start training';
  trainButton.disabled = !ready || (pending && !running);
  stepButton.disabled = !ready || running || pending;
  resetButton.disabled = !ready || running || pending || !batches;
  yaw.disabled = pitch.disabled = rate.disabled = !ready;
}

function draw() {
  frame = undefined;
  if (!ready) return;
  const { direction } = orbitView(Number(yaw.value), Number(pitch.value));
  mesh.draw(targetContext, renderSize, direction);
  preview.draw({ direction, gridSize: renderSize, frameRadius: FRAME_RADIUS });
}

function queueDraw() {
  frame ??= requestAnimationFrame(() => {
    try { draw(); } catch (error) { report(error); }
  });
}

function fillBatch() {
  const grid = rayGrid(renderSize);
  for (let sample = 0; sample < RAYS_PER_BATCH; sample++) {
    const capture = captures[Math.floor(Math.random() * captures.length)];
    const candidates = sample % 4 === 0 && capture.hits.length ? capture.hits : grid.pixels;
    const pixel = candidates[Math.floor(Math.random() * candidates.length)];
    writeViewPlaneRay(inputs.data, sample * 6, capture.view, grid.offsets, pixel);
    for (let channel = 0; channel < 4; channel++) targets.data[sample * 4 + channel] = capture.pixels[pixel * 4 + channel] / 255;
  }
}

async function train(single = false) {
  if (pending) return;
  pending = true;
  updateControls();
  try {
    do {
      const count = single ? 1 : 4;
      for (let index = 0; index < count; index++) {
        fillBatch();
        batches = model.step(inputs, targets, { measureLoss: index === count - 1 });
      }
      const done = model.fence();
      while (!done()) await new Promise(resolve => setTimeout(resolve, 0));
      if (!ready) return;
      const loss = model.readLoss();
      if (!Number.isFinite(loss)) throw new Error('WebGL training produced a non-finite loss.');
      get('batches').value = batches;
      get('loss').value = loss.toFixed(4);
      if (single || !running || batches % 16 === 0) queueDraw();
    } while (running && !single);
  } catch (error) {
    report(error);
  } finally {
    pending = false;
    updateControls();
  }
}

function learningRate() {
  return 10 ** Number(rate.value);
}

rate.addEventListener('input', () => {
  const value = learningRate();
  const display = String(Number(value.toPrecision(3)));
  get('rate-value').value = display;
  rate.setAttribute('aria-valuetext', display);
  try { model.setLearningRate(value); } catch (error) { report(error); }
});

trainButton.addEventListener('click', () => {
  running = !running;
  status.textContent = running ? 'Training on captured rays.' : 'Training paused.';
  updateControls();
  if (running) void train();
});
stepButton.addEventListener('click', () => { void train(true); });
resetButton.addEventListener('click', () => {
  try {
    model.reset();
    batches = 0;
    get('batches').value = '0';
    get('loss').value = '—';
    status.textContent = 'Weights reset.';
    updateControls();
    queueDraw();
  } catch (error) { report(error); }
});
for (const input of [yaw, pitch]) input.addEventListener('input', queueDraw);
for (const canvas of [target, prediction]) {
  let drag;
  canvas.addEventListener('pointerdown', event => {
    if (!ready || !event.isPrimary || event.button !== 0) return;
    drag = { x: event.clientX, y: event.clientY, yaw: Number(yaw.value), pitch: Number(pitch.value) };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', event => {
    if (!drag || !event.isPrimary) return;
    const angle = drag.yaw - (event.clientX - drag.x) * 0.65;
    yaw.value = angle - Math.floor((angle + 180) / 360) * 360;
    pitch.value = drag.pitch + (event.clientY - drag.y) * 0.4;
    queueDraw();
  });
  canvas.addEventListener('lostpointercapture', () => { drag = undefined; });
}

async function init() {
  if (!gl) throw new Error('WebGL 2 is required.');
  model = glNeural({ inputShape: [6] })
    .addLayer(rayBins({ bins: 12 }))
    .save('ray')
    .addLayer(transformer({ heads: 2, headWidth: 8, feedForwardWidth: 24 }), { id: 'block', save: { scores: 'scores' } })
    .addLayer(flatten())
    .addLayer(concatFrom('scores'))
    .addLayer(dense({ units: 64 }), { id: 'hidden1' })
    .addLayer(sigmoid())
    .addLayer(concatFrom('ray'))
    .addLayer(dense({ units: 64 }), { id: 'hidden2' })
    .addLayer(sigmoid())
    .addLayer(dense({ units: 4 }), { id: 'rgba' })
    .addLayer(sigmoid())
    .compileGpu({ gl, seed: 42, batchCapacity: RAYS_PER_BATCH,
      loss: rgbaLoss(), optimizer: adam({ learningRate: learningRate() }) });

  preview = model.compileRayPass({
    uniforms: { direction: 'vec3', gridSize: 'float', frameRadius: 'float' },
    inputGLSL: [
      'bool modelInput(out float ray[6]) {',
      '  vec2 uv = (gl_FragCoord.xy * (2.0 / gridSize) - 1.0) * frameRadius;',
      '  ray[0] = uv.x; ray[1] = uv.y; ray[2] = 0.0;',
      '  ray[3] = direction.x; ray[4] = direction.y; ray[5] = direction.z;',
      '  return dot(uv, uv) <= 1.0;',
      '}',
    ].join('\n'),
  });
  mesh = createMeshRenderer('Transformer block source mesh');
  const asset = Object.values(assetGroups).flat().find(entry => entry.id === 'bench');
  mesh.activate((await mesh.load(asset)).model);

  const captureContext = new OffscreenCanvas(renderSize, renderSize).getContext('2d', { willReadFrequently: true });
  const grid = rayGrid(renderSize);
  const total = 24;
  for (let index = 0; index < total; index++) {
    const view = index === 0 ? orbitView(...asset.view) : trainingView(index - 1, total - 1);
    mesh.draw(captureContext, renderSize, view.direction);
    const pixels = captureContext.getImageData(0, 0, renderSize, renderSize).data;
    captures.push({ view, pixels, hits: grid.pixels.filter(pixel => pixels[pixel * 4 + 3] >= 128) });
    if (index % 4 === 0) await new Promise(resolve => requestAnimationFrame(resolve));
  }
  status.textContent = '24 training views ready.';
  ready = true;
  updateControls();
  draw();
}

window.addEventListener('pagehide', event => {
  if (event.persisted) return;
  running = ready = false;
  if (frame !== undefined) cancelAnimationFrame(frame);
  model?.dispose();
});
init().catch(report);
