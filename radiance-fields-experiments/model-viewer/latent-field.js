// Matches the 64³ NHWC / XYZC PyTorch pipeline in 000101.py.
import { project } from './denoiser.js';

export function dense(x, tensors, prefix, relu = false) {
  const bias = tensors[prefix + '.bias'];
  const y = new Float32Array(bias.length);
  project(x, tensors[prefix + '.weight'], bias, y, relu);
  return y;
}

export function normalize(z, tensors, prefix) {
  const mean = z.reduce((a, b) => a + b, 0) / z.length;
  const variance = z.reduce((a, b) => a + (b - mean) ** 2, 0) / z.length;
  const scale = Math.sqrt(variance + 1e-5);
  const w = tensors[prefix + '.weight'], b = tensors[prefix + '.bias'];
  return z.map((v, i) => (v - mean) * w[i] / scale + b[i]);
}

function encode(x, tensors, name) {
  // The image encoder starts with Flatten, so its parameter indices start at one.
  const start = name === 'image_encoder' ? 1 : 0;
  const h = dense(x, tensors, name + '.' + start, true);
  const z = dense(h, tensors, name + '.' + (start + 2));
  return normalize(z, tensors, name + '.' + (start + 3));
}

export function imageCode(image, tensors) {
  const background = [.068, .073, .101];
  return encode(image.map((v, i) => v - background[i % 3]), tensors, 'image_encoder');
}

export function fieldCode(field, tensors) {
  const projections = new Float32Array(3 * 64 * 64 * 5);
  for (let x = 0; x < 64; x++) for (let y = 0; y < 64; y++) for (let z = 0; z < 64; z++) {
    const i = 4 * (4096 * x + 64 * y + z), alpha = field[i + 3];
    for (let plane = 0; plane < 3; plane++) {
      const index = plane === 0 ? x * 64 + y : plane === 1 ? x * 64 + z : y * 64 + z;
      const depth = plane === 0 ? z : plane === 1 ? y : x;
      const j = 5 * (plane * 4096 + index);
      for (let c = 0; c < 3; c++) projections[j + c] += alpha * field[i + c];
      projections[j + 3] += alpha;
      projections[j + 4] += alpha * (depth * 2 / 63 - 1);
    }
  }
  for (let i = 0; i < projections.length; i += 5) {
    const mass = Math.max(1, projections[i + 3]);
    for (let c = 0; c < 5; c++) projections[i + c] /= c === 3 ? 8 : mass;
  }
  return encode(projections, tensors, 'field_encoder');
}

export function decodeCode(code, tensors) {
  if (code.length !== tensors['field_encoder.3.bias'].length || !code.every(Number.isFinite)) throw Error('Invalid latent vector');
  const planes = dense(dense(code, tensors, 'planes.0', true), tensors, 'planes.2');
  return decodePlanes(planes, tensors);
}

export function decodePlanes(planes, tensors) {
  const field = new Float32Array(64 ** 3 * 4);
  const sum = new Float32Array(8), h = new Float32Array(tensors['rgba.0.bias'].length), logits = new Float32Array(4);
  const w1 = tensors['rgba.0.weight'], b1 = tensors['rgba.0.bias'];
  const w2 = tensors['rgba.2.weight'], b2 = tensors['rgba.2.bias'];
  let i = 0;
  for (let x = 0; x < 64; x++) for (let y = 0; y < 64; y++) for (let z = 0; z < 64; z++) {
    const xy = 8 * (64 * x + y), xz = 8 * (4096 + 64 * x + z), yz = 8 * (8192 + 64 * y + z);
    for (let c = 0; c < 8; c++) sum[c] = planes[xy+c] + planes[xz+c] + planes[yz+c];
    project(sum, w1, b1, h, true);
    project(h, w2, b2, logits, false);
    for (let c = 0; c < 4; c++) field[i++] = 1 / (1 + Math.exp(-logits[c]));
  }
  return field;
}
