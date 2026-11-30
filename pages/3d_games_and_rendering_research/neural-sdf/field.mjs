import { frameRadius } from './mesh-rays.mjs?v=4';

export const REFERENCE_SLICE_SIDE = 128;
export const DISTANCE_BAND = 0.18;
const behindBand = 0.05;
const visibilityMargin = 0.025;

function dot(x, y, z, vector) {
  return x * vector[0] + y * vector[1] + z * vector[2];
}

function viewGap(x, y, z, { side, right, up, direction, depths }) {
  const scale = side / (2 * frameRadius);
  const px = Math.floor(dot(x, y, z, right) * scale + (side - 1) * 0.5);
  const py = Math.floor(dot(x, y, z, up) * scale + (side - 1) * 0.5);
  if (px < 0 || py < 0 || px + 1 >= side || py + 1 >= side) return -Infinity;

  const i = py * side + px;
  // Require free-space evidence from all four neighboring pixels at a silhouette.
  const depth = Math.min(depths[i], depths[i + 1], depths[i + side], depths[i + side + 1]);
  return depth - dot(x, y, z, direction);
}

function writeTarget(data, sample, distance, capture, pixel) {
  const offset = sample * 5;
  data[offset] = distance;
  for (let channel = 0; channel < 4; channel++) {
    data[offset + channel + 1] = capture.rgba[pixel + channel] / 255;
  }
}

// Exact surface samples keep held-out color metrics independent of field offsets.
export function sampleSurfacePoints({ inputs, targets }, captures, rng) {
  for (let i = 0; i < targets.shape[0]; i++) {
    const capture = captures[Math.floor(rng() * captures.length)];
    const pixel = capture.hits[Math.floor(rng() * capture.hits.length)];
    inputs.data.set(capture.positions.subarray(pixel, pixel + 3), i * 3);
    writeTarget(targets.data, i, 0, capture, pixel);
  }
}

export function samplePoints({ inputs, targets }, captures, rng) {
  for (let i = 0; i < targets.shape[0]; i++) {
    if (i % 16 === 15) {
      // Anchor the field in visible empty space, including rays that miss the mesh.
      const point = [2 * rng() - 1, 2 * rng() - 1, 2 * rng() - 1];
      const clearance = 0.08;
      if (captures.some(capture => viewGap(...point, capture) > clearance)) {
        inputs.data.set(point, i * 3);
        targets.data.set([clearance, 0, 0, 0, 0], i * 5);
        continue;
      }
    }
    const capture = captures[Math.floor(rng() * captures.length)];
    const { hits, positions, direction } = capture;
    const pixel = hits[Math.floor(rng() * hits.length)];
    const kind = i % 8;
    let offset = 0;
    if (kind >= 2 && kind <= 3) offset = -behindBand * rng();
    if (kind >= 4 && kind <= 6) offset = behindBand * (0.15 + 0.85 * rng());
    if (kind === 7) offset = -(behindBand + rng() * 0.65);

    // Keep the entire ray sample inside the network's input cube.
    for (const [axis, component] of direction.entries()) {
      const toward = component * Math.sign(offset);
      if (toward === 0) continue;
      const limit = (Math.sign(toward) - positions[pixel + axis]) / toward;
      offset = Math.sign(offset) * Math.min(Math.abs(offset), limit);
    }
    const x = positions[pixel] + direction[0] * offset;
    const y = positions[pixel + 1] + direction[1] * offset;
    const z = positions[pixel + 2] + direction[2] * offset;
    inputs.data.set([x, y, z], i * 3);
    let target = Math.min(DISTANCE_BAND, -offset);
    if (offset > 0) {
      // First-hit depth only establishes free space on the camera side.
      const seenFree = captures.some(view => view !== capture && viewGap(x, y, z, view) > visibilityMargin);
      target = seenFree ? offset : -0.65 * offset;
    }
    writeTarget(targets.data, i, target, capture, pixel);
  }
}

export function referenceSlice(captures, z) {
  const side = REFERENCE_SLICE_SIDE;
  const pixels = new Float32Array(side ** 2);
  for (let row = 0; row < side; row++) {
    const y = (row + 0.5) * 2 / side - 1;
    for (let column = 0; column < side; column++) {
      const x = (column + 0.5) * 2 / side - 1;
      let gap = -Infinity;
      for (const capture of captures) gap = Math.max(gap, viewGap(x, y, z, capture));
      pixels[row * side + column] = Math.max(-DISTANCE_BAND, Math.min(DISTANCE_BAND, gap));
    }
  }
  return pixels;
}
