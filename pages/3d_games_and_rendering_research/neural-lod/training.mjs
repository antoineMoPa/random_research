import { trackWebGLContext } from '../../../lib/webgl-context-log.mjs?v=3';
import { createAttentionTrainer } from './attention-model.mjs?v=18';
import { createRaySamples } from './ray-samples.mjs?v=1';
import { RAYS_PER_BATCH } from './rays.mjs?v=10';

const samples = createRaySamples();
let trainer, gl;
let running = false;
let generation = 0;
let steps = 0;
let rate = 0.002;
let dropoutRate = 0;
let loss;
let endStep = Infinity;

function trainBatch() {
  const { inputs, targets } = samples.batch();
  steps = trainer.step(inputs, targets, { dropoutRate, measureLoss: true });
}

function trainSlice(id) {
  if (!running || id !== generation) return;
  const end = Math.min(steps + 4, endStep);
  while (steps < end) trainBatch();
  const ready = trainer.fence();
  function poll() {
    if (!ready()) {
      setTimeout(poll, 0);
    } else if (id === generation) {
      if (steps < endStep) trainSlice(id);
      else stop();
    }
  }
  setTimeout(poll, 0);
}

function stop() {
  running = false;
  generation++;
  endStep = Infinity;
}

self.onmessage = ({ data }) => {
  switch (data.type) {
    case 'addView':
      samples.addView(data.buffer, data.view);
      break;
    case 'play':
      if (trainer && !running && samples.count) {
        endStep = data.until ?? Infinity;
        if (steps < endStep) {
          running = true;
          trainSlice(generation);
        }
      }
      break;
    case 'pause':
      stop();
      break;
    case 'step':
      if (trainer && !running && samples.count) trainBatch();
      break;
    case 'rate':
      rate = data.value;
      trainer?.setLearningRate(rate);
      break;
    case 'dropout':
      dropoutRate = data.value;
      break;
    case 'reset':
      stop();
      trainer?.dispose();
      gl ??= trackWebGLContext(new OffscreenCanvas(1, 1).getContext('webgl2'),
        self.name || 'Neural LOD training worker');
      if (!gl) throw new Error('WebGL 2 is required in the Neural LOD training worker.');
      trainer = createAttentionTrainer(gl, data.variant, data.hiddenSize, data.attentionSize, RAYS_PER_BATCH);
      trainer.setLearningRate(rate);
      steps = 0;
      samples.reset(data.rayEncoding);
      loss = undefined;
      break;
    case 'snapshot': {
      const losses = Float32Array.from(trainer?.drainLosses() ?? [], batchLoss => {
        if (!Number.isFinite(batchLoss)) throw new Error('WebGL training produced a non-finite loss.');
        loss = loss === undefined ? batchLoss : loss * 0.95 + batchLoss * 0.05;
        return loss;
      });
      const includeWeights = data.atStep === undefined ? losses.length > 0 : steps === data.atStep;
      const weights = includeWeights ? trainer?.snapshot() : undefined;
      self.postMessage({ revision: data.revision, steps, loss, losses, weights },
        [losses.buffer, ...(weights?.parameters ?? []).map(({ data }) => data.buffer)]);
      break;
    }
  }
};
