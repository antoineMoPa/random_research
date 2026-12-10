import { project } from './denoiser.js';

const FEATURES = 12;
const PRIOR_POOL = 8;
const PRIOR_SIDE = 16;
const PRIOR_WIDTH = 192;
const FIELD_WIDTH = 24;
const sigmoid = value => 1 / (1 + Math.exp(-value));
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

function convolution(image, side, channels, outputs, get, name) {
  const weights = get(`${name}.weight`), bias = get(`${name}.bias`);
  const result = new Float32Array(side * side * outputs);
  for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) {
    for (let k = 0; k < outputs; k++) {
      let sum = bias[k];
      for (let c = 0; c < channels; c++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        if (x + dx < 0 || x + dx >= side || y + dy < 0 || y + dy >= side) continue;
        sum += image[((y + dy) * side + x + dx) * channels + c] * weights[((k * channels + c) * 3 + dy + 1) * 3 + dx + 1];
      }
      result[(y * side + x) * outputs + k] = Math.max(0, sum);
    }
  }
  return result;
}

function resampleVolume(volume, from, to) {
  if (from === to) return volume;
  const out = new Float32Array(to ** 3 * 4);
  const ratio = (from - 1) / (to - 1);
  const low = Int32Array.from({length: to}, (_, i) => Math.floor(i * ratio));
  const high = low.map(value => Math.min(from - 1, value + 1));
  const weight = Float64Array.from(low, (value, i) => i * ratio - value);
  for (let x = 0; x < to; x++) for (let y = 0; y < to; y++) for (let z = 0; z < to; z++) {
    const target = ((x * to + y) * to + z) * 4;
    for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) for (let c = 0; c < 2; c++) {
      const src = (((a ? high[x] : low[x]) * from + (b ? high[y] : low[y])) * from + (c ? high[z] : low[z])) * 4;
      const scale = (a ? weight[x] : 1 - weight[x]) * (b ? weight[y] : 1 - weight[y]) * (c ? weight[z] : 1 - weight[z]);
      for (let k = 0; k < 4; k++) out[target + k] += volume[src + k] * scale;
    }
  }
  return out;
}

function coarseField(features, side, get) {
  const pooled = new Float32Array(FEATURES * PRIOR_POOL ** 2);
  for (let c = 0; c < FEATURES; c++) for (let y = 0; y < PRIOR_POOL; y++) for (let x = 0; x < PRIOR_POOL; x++) {
    const y0 = Math.floor(y * side / PRIOR_POOL), y1 = Math.ceil((y + 1) * side / PRIOR_POOL);
    const x0 = Math.floor(x * side / PRIOR_POOL), x1 = Math.ceil((x + 1) * side / PRIOR_POOL);
    let sum = 0;
    for (let i = y0; i < y1; i++) for (let j = x0; j < x1; j++) sum += features[(i * side + j) * FEATURES + c];
    pooled[(c * PRIOR_POOL + y) * PRIOR_POOL + x] = sum / ((y1 - y0) * (x1 - x0));
  }
  const hidden = new Float32Array(PRIOR_WIDTH), field = new Float32Array(PRIOR_SIDE ** 3 * 4);
  project(pooled, get('prior.0.weight'), get('prior.0.bias'), hidden, true);
  project(hidden, get('prior.2.weight'), get('prior.2.bias'), field, false);
  return field.map(sigmoid);
}

export function imageConditionedField(image, base, {imageSide, fieldSide}, get) {
  const first = convolution(image, imageSide, 3, FEATURES, get, 'encode.0');
  const features = convolution(first, imageSide, FEATURES, FEATURES, get, 'encode.2');
  const channels = 3 + FEATURES + 2;
  const planes = new Float32Array(imageSide ** 2 * channels);
  const surfaceW = get('surface.weight'), surfaceB = get('surface.bias');
  for (let pixel = 0; pixel < imageSide ** 2; pixel++) {
    const offset = pixel * channels;
    planes.set(image.subarray(3 * pixel, 3 * pixel + 3), offset);
    planes.set(features.subarray(FEATURES * pixel, FEATURES * (pixel + 1)), offset + 3);
    let depth = surfaceB[0], alpha = surfaceB[1];
    for (let i = 0; i < FEATURES; i++) {
      depth += surfaceW[i] * features[pixel * FEATURES + i];
      alpha += surfaceW[FEATURES + i] * features[pixel * FEATURES + i];
    }
    planes[offset + channels - 2] = Math.tanh(depth);
    planes[offset + channels - 1] = sigmoid(alpha);
  }
  if (!base) base = resampleVolume(coarseField(features, imageSide, get), PRIOR_SIDE, fieldSide);
  const side = Math.min(32, fieldSide), coarse = resampleVolume(base, fieldSide, side);
  const result = new Float32Array(coarse.length);
  const inputs = new Float32Array(channels + 6), hidden = new Float32Array(FIELD_WIDTH);
  const mixed = new Float32Array(FIELD_WIDTH), residual = new Float32Array(4);
  const [iw, ib, hw, hb, ow, ob] = ['0.weight', '0.bias', '2.weight', '2.bias', '4.weight', '4.bias'].map(name => get(`refine.${name}`));
  const yaw = 139 * Math.PI / 180, pitch = 35.26438968 * Math.PI / 180;
  const sa = Math.sin(yaw), ca = Math.cos(yaw), sb = Math.sin(pitch), cb = Math.cos(pitch);
  const coord = i => i * 2 / (side - 1) - 1;
  const pixelCoord = value => clamp((value / 1.08 + 1) * imageSide / 2 - 0.5, 0, imageSide - 1);
  for (let i = 0; i < side; i++) for (let j = 0; j < side; j++) for (let k = 0; k < side; k++) {
    const x = coord(i), y = coord(j), z = coord(k), idx = ((i * side + j) * side + k) * 4;
    const u = pixelCoord(x * ca - z * sa), v = pixelCoord(-x * sa * sb + y * cb - z * ca * sb);
    const u0 = Math.floor(u), v0 = Math.floor(v), u1 = Math.min(imageSide - 1, u0 + 1), v1 = Math.min(imageSide - 1, v0 + 1);
    const fu = u - u0, fv = v - v0;
    for (let c = 0; c < channels; c++) {
      const lower = planes[(v0 * imageSide + u0) * channels + c] * (1 - fu) + planes[(v0 * imageSide + u1) * channels + c] * fu;
      const upper = planes[(v1 * imageSide + u0) * channels + c] * (1 - fu) + planes[(v1 * imageSide + u1) * channels + c] * fu;
      inputs[c] = lower * (1 - fv) + upper * fv;
    }
    inputs.set(coarse.subarray(idx, idx + 4), channels);
    const depth = (x * sa * cb + y * sb + z * ca * cb) / Math.sqrt(3);
    inputs[channels + 4] = depth;
    inputs[channels + 5] = depth - inputs[channels - 2];
    project(inputs, iw, ib, hidden, true);
    project(hidden, hw, hb, mixed, true);
    project(mixed, ow, ob, residual, false);
    result.set(residual, idx);
  }
  const delta = resampleVolume(result, side, fieldSide);
  return base.map((value, index) => clamp(value + delta[index], 0, 1));
}
