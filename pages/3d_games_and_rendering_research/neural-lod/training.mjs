import { VARIANTS, createNetwork, seededRandom } from './network.mjs?v=10';
import {
  CAPTURE_GRID, COMPONENTS, RAYS_PER_BATCH, RAY_ENCODING, rayGrid, writeEntryRay, writeImagePlaneRay, writeViewPlaneRay,
} from './rays.mjs?v=10';

const captureGrid = rayGrid(CAPTURE_GRID);
const ray = new Float32Array(COMPONENTS.length);
const views = [];
const rayWriters = {
  [RAY_ENCODING.SPHERE_ENTRY]: writeEntryRay,
  [RAY_ENCODING.IMAGE_PLANE]: writeImagePlaneRay,
  [RAY_ENCODING.VIEW_PLANE]: writeViewPlaneRay,
};
let model = createNetwork();
let random = seededRandom(72);
let timer;
let rate = 0.002;
let dropoutRate = 0;
let loss;
let pendingLosses = [];
let endStep = Infinity;
let writeRay = writeEntryRay;

function trainBatch() {
  let total = 0;
  for (let sample = 0; sample < RAYS_PER_BATCH; sample++) {
    const view = views[Math.floor(random() * views.length)];
    const candidates = sample % 4 === 0 && view.hits.length ? view.hits : captureGrid.pixels;
    const index = candidates[Math.floor(random() * candidates.length)];
    writeRay(ray, 0, view.camera, captureGrid.offsets, index);
    total += model.accumulate(ray, view.pixels, index, dropoutRate);
  }
  model.update(RAYS_PER_BATCH, rate);
  const batchLoss = total / RAYS_PER_BATCH;
  loss = loss === undefined ? batchLoss : loss * 0.95 + batchLoss * 0.05;
  pendingLosses.push(loss);
}

function trainSlice() {
  const deadline = performance.now() + 16;
  do trainBatch(); while (model.steps < endStep && performance.now() < deadline);
  if (model.steps < endStep) timer = setTimeout(trainSlice, 0);
  else stop();
}

function stop() {
  clearTimeout(timer);
  timer = undefined;
  endStep = Infinity;
}

self.onmessage = ({ data }) => {
  switch (data.type) {
    case 'addView': {
      const pixels = new Uint8ClampedArray(data.buffer);
      const hits = Uint16Array.from(captureGrid.pixels.filter(index => pixels[index * 4 + 3] >= 128));
      views.push({ pixels, hits, camera: data.view });
      break;
    }
    case 'play':
      if (timer === undefined && views.length) {
        endStep = data.until ?? Infinity;
        if (model.steps < endStep) trainSlice();
      }
      break;
    case 'pause':
      stop();
      break;
    case 'step':
      if (timer === undefined && views.length) trainBatch();
      break;
    case 'rate':
      rate = data.value;
      break;
    case 'dropout':
      dropoutRate = data.value;
      break;
    case 'reset':
      stop();
      model = createNetwork(VARIANTS[data.variant], data.hiddenSize, data.attentionSize);
      writeRay = rayWriters[data.rayEncoding] ?? writeEntryRay;
      random = seededRandom(72);
      loss = undefined;
      pendingLosses = [];
      break;
    case 'snapshot': {
      const losses = Float32Array.from(pendingLosses);
      pendingLosses = [];
      const includeWeights = data.atStep === undefined ? losses.length > 0 : model.steps === data.atStep;
      const weights = includeWeights ? model.snapshot() : undefined;
      self.postMessage({ revision: data.revision, steps: model.steps, loss, losses, weights },
        [losses.buffer, ...Object.values(weights ?? {}).map(values => values.buffer)]);
      break;
    }
  }
};
