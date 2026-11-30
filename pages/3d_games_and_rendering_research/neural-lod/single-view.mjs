import { reportWebGLContextEvent } from '../../../lib/webgl-context-log.mjs?v=3';
import { assetGroups } from './assets.mjs?v=10';
import { createAttentionPreview } from './attention-model.mjs?v=18';
import { createMeshRenderer } from './mesh.mjs?v=13';
import { DEFAULT_HIDDEN_SIZE, HIDDEN_SIZES } from './network.mjs?v=11';
import { measureRgba } from './quality.mjs?v=10';
import { CAPTURE_GRID, RAY_ENCODING, trainingView } from './rays.mjs?v=10';

const get = id => document.getElementById(id);
const form = get('fit');
const viewCount = get('view-count');
const previewSelect = get('preview-view');
const width = get('hidden-size');
const batches = get('batches');
const rate = get('rate');
const train = get('train');
const cancel = get('cancel');
const status = get('status');
const error = get('error');
const targetContext = get('target').getContext('2d');
const capture = new OffscreenCanvas(CAPTURE_GRID, CAPTURE_GRID);
const captureContext = capture.getContext('2d', { willReadFrequently: true });
const hoverVan = Object.values(assetGroups).flat().find(asset => asset.id === 'hover-van');
const heldOut = [44, 68, 95, 150];
const firstView = 56;
const cameras = Array.from({ length: 192 }, (_, index) => trainingView(index, 192));
const captures = new Map();
const attentionSize = 24;
const formatter = new Intl.NumberFormat();
const nextFrame = () => new Promise(resolve => requestAnimationFrame(resolve));
let mesh;
let job;

function trainingOrder() {
  // Grow nested sets by adding the angle farthest from its nearest selected angle.
  const selected = [firstView];
  const scores = new Float64Array(cameras.length).fill(-Infinity);
  while (selected.length < 64) {
    const direction = cameras[selected[selected.length - 1]].direction;
    let best = -1;
    for (const [index, camera] of cameras.entries()) {
      if (selected.includes(index) || heldOut.includes(index)) continue;
      const similarity = camera.direction.reduce((sum, value, axis) => sum + value * direction[axis], 0);
      scores[index] = Math.max(scores[index], similarity);
      if (best < 0 || scores[index] < scores[best]) best = index;
    }
    selected.push(best);
  }
  return selected;
}

const orderedTrainingViews = trainingOrder();

for (const size of HIDDEN_SIZES) width.append(new Option(String(size), String(size)));
width.value = String(DEFAULT_HIDDEN_SIZE);

function reportError(problem) {
  error.textContent = problem.message ?? String(problem);
  error.hidden = false;
  status.textContent = 'Fit stopped.';
}

function updateRate() {
  const value = Number((10 ** Number(rate.value)).toPrecision(3)).toString();
  get('rate-value').textContent = value;
  rate.setAttribute('aria-valuetext', value);
}

function lockControls(running) {
  for (const control of [viewCount, width, rate, batches, train]) control.disabled = running || !mesh;
  cancel.disabled = !running;
  previewSelect.disabled = running || previewSelect.options.length < 2;
}

function captureView(index) {
  if (!captures.has(index)) {
    mesh.draw(captureContext, CAPTURE_GRID, cameras[index].direction);
    captures.set(index, captureContext.getImageData(0, 0, CAPTURE_GRID, CAPTURE_GRID));
  }
  return captures.get(index);
}

function updatePreviewChoices(training) {
  const groups = [['Training', training], ['Held out', job?.complete ? heldOut : []]];
  previewSelect.replaceChildren();
  for (const [label, indices] of groups) {
    if (!indices.length) continue;
    const group = document.createElement('optgroup');
    group.label = label;
    for (const index of indices) group.append(new Option(`View ${index + 1}`, String(index)));
    previewSelect.append(group);
  }
  previewSelect.value = String(firstView);
}

function clearRows() {
  for (const id of ['sphere', 'plane']) {
    get(id).hidden = true;
    get(`${id}-steps`).textContent = '0';
    for (const metric of ['loss', 'psnr', 'iou', 'color']) get(`${id}-${metric}`).textContent = '—';
  }
}

function releaseJob() {
  if (!job) return;
  clearInterval(job.poll);
  for (const { worker, shader } of job.runs) {
    worker.terminate();
    shader.dispose();
  }
  job = undefined;
}

function percent(value) {
  return value === null ? '—' : `${(100 * value).toFixed(1)}%`;
}

function decibels(value) {
  return Number.isFinite(value) ? `${value.toFixed(1)} dB` : '∞ dB';
}

function measureView(run, index) {
  run.shader.draw(cameras[index], CAPTURE_GRID);
  return measureRgba(captures.get(index).data, run.shader.readPixels(), CAPTURE_GRID);
}

function showPreview() {
  const index = Number(previewSelect.value);
  if (!captures.has(index)) return;
  get('target-caption').textContent = `${heldOut.includes(index) ? 'Held-out' : 'Training'} target · view ${index + 1}`;
  targetContext.putImageData(captures.get(index), 0, 0);
  if (!job?.complete) return;
  for (const run of job.runs) {
    const { iou, psnr, coveredRgbMae } = measureView(run, index);
    get(`${run.id}-psnr`).textContent = decibels(psnr);
    get(`${run.id}-iou`).textContent = percent(iou);
    get(`${run.id}-color`).textContent = percent(coveredRgbMae);
    get(run.id).hidden = false;
  }
}

function recordHistory(current, sums, trainingCount) {
  const row = get('run-history').insertRow(0);
  const columns = [current.training.length, formatter.format(current.total), current.hiddenSize, current.displayRate];
  for (const { id } of current.runs) {
    columns.push(decibels(sums[id].training / trainingCount), decibels(sums[id].heldOut / heldOut.length));
  }
  for (const value of columns) row.insertCell().textContent = value;
  get('history-section').hidden = false;
}

async function evaluate(current) {
  clearInterval(current.poll);
  status.textContent = 'Scoring training and held-out views…';
  const includedTraining = current.training.slice(0, 4);
  const sums = { sphere: { training: 0, heldOut: 0 }, plane: { training: 0, heldOut: 0 } };
  for (const [split, indices] of [['training', includedTraining], ['heldOut', heldOut]]) {
    for (const index of indices) {
      for (const run of current.runs) sums[run.id][split] += measureView(run, index).psnr;
      await nextFrame();
      if (job !== current) return;
    }
  }
  current.complete = true;
  recordHistory(current, sums, includedTraining.length);
  updatePreviewChoices(current.training);
  showPreview();
  lockControls(false);
  status.textContent = `Both models completed ${formatter.format(current.total)} batches.`;
}

function fail(current, problem) {
  if (job !== current) return;
  releaseJob();
  clearRows();
  updatePreviewChoices([firstView]);
  showPreview();
  lockControls(false);
  reportError(problem);
}

function startRun(current, id, encoding) {
  const shader = createAttentionPreview(get(id), 'sigmoid', current.hiddenSize, attentionSize, encoding);
  const worker = new Worker(new URL('./training.mjs?v=18', import.meta.url), { type: 'module', name: `Single-view ${id} training worker` });
  const run = { id, shader, worker, pending: false, finished: false };
  current.runs.push(run);
  worker.onmessage = ({ data }) => {
    if (job !== current || reportWebGLContextEvent(data)) return;
    run.pending = false;
    get(`${id}-steps`).textContent = formatter.format(data.steps);
    get(`${id}-loss`).textContent = data.loss?.toFixed(4) ?? '—';
    if (!data.weights) return;
    shader.upload(data.weights);
    run.finished = true;
    worker.terminate();
    if (current.runs.every(item => item.finished)) evaluate(current).catch(problem => fail(current, problem));
  };
  worker.onerror = event => fail(current, event.message || 'Could not run the training worker.');

  worker.postMessage({
    type: 'reset', variant: 'sigmoid', hiddenSize: current.hiddenSize, attentionSize, rayEncoding: encoding,
  });
  worker.postMessage({ type: 'rate', value: current.rate });
  for (const index of current.training) {
    const buffer = captures.get(index).data.buffer.slice(0);
    worker.postMessage({ type: 'addView', view: cameras[index], buffer }, [buffer]);
  }
  worker.postMessage({ type: 'play', until: current.total });
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (!mesh || train.disabled || !form.reportValidity()) return;
  releaseJob();
  clearRows();
  lockControls(true);
  error.hidden = true;
  const current = {
    training: orderedTrainingViews.slice(0, Number(viewCount.value)),
    total: Number(batches.value),
    hiddenSize: Number(width.value),
    rate: 10 ** Number(rate.value),
    displayRate: get('rate-value').textContent,
    runs: [],
    complete: false,
  };
  job = current;
  updatePreviewChoices([firstView]);
  showPreview();
  const planeEncoding = current.training.length === 1 ? RAY_ENCODING.IMAGE_PLANE : RAY_ENCODING.VIEW_PLANE;
  get('plane-caption').textContent = current.training.length === 1 ? 'Image-plane (u, v)' : 'Image-plane (u, v) + direction';
  const indices = [...current.training, ...heldOut];
  try {
    for (const [position, index] of indices.entries()) {
      if (!captures.has(index)) {
        status.textContent = `Preparing view ${position + 1} / ${indices.length}…`;
        await nextFrame();
        if (job !== current) return;
        captureView(index);
      }
    }
    status.textContent = `Fitting both models for ${formatter.format(current.total)} batches…`;
    startRun(current, 'sphere', RAY_ENCODING.SPHERE_ENTRY);
    startRun(current, 'plane', planeEncoding);
    current.poll = setInterval(() => {
      for (const run of current.runs) {
        if (run.finished || run.pending) continue;
        run.pending = true;
        run.worker.postMessage({ type: 'snapshot', atStep: current.total });
      }
    }, 350);
  } catch (problem) {
    fail(current, problem);
  }
});

cancel.addEventListener('click', () => {
  releaseJob();
  clearRows();
  updatePreviewChoices([firstView]);
  showPreview();
  lockControls(false);
  status.textContent = 'Fit canceled.';
});
previewSelect.addEventListener('change', showPreview);
rate.addEventListener('input', updateRate);
updateRate();

try {
  const renderer = createMeshRenderer('Single-view source mesh');
  renderer.activate((await renderer.load(hoverVan)).model);
  mesh = renderer;
  captureView(firstView);
  updatePreviewChoices([firstView]);
  showPreview();
  lockControls(false);
  status.textContent = 'The training raster is ready.';
} catch (problem) {
  reportError(problem);
}
