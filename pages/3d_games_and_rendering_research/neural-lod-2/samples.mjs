import { rayGrid, orbitView, trainingView } from './rays.mjs?v=10';

export const CAPTURE_SIDE = 64;
export const BATCH_SIZE = 64;
export const HOLDOUT_SIZE = 256;

export function seededRandom(seed) {
  let state = seed;
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

export function rayValues(view, x = 0, y = 0) {
  return Float32Array.of(x, y, ...view.direction);
}

export function createSamples(renderer) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = CAPTURE_SIDE;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  const grid = rayGrid(CAPTURE_SIDE);
  const random = seededRandom(72);
  const angles = seededRandom(127519);
  const views = [];
  let cursor = 0;

  function capture(view) {
    renderer.draw(context, CAPTURE_SIDE, view.direction);
    const pixels = context.getImageData(0, 0, CAPTURE_SIDE, CAPTURE_SIDE).data;
    const hits = grid.pixels.filter(index => pixels[index * 4 + 3] >= 128);
    return { view, pixels, hits };
  }

  function batch(size, candidates = views, randomValue = random) {
    const inputs = { shape: [size, 5, 1], data: new Float32Array(size * 5) };
    const targets = { shape: [size, 4], data: new Float32Array(size * 4) };
    for (let i = 0; i < size; i++) {
      const { view, pixels, hits } = candidates[Math.floor(randomValue() * candidates.length)];
      const indices = i % 4 === 0 && hits.length ? hits : grid.pixels;
      const pixel = indices[Math.floor(randomValue() * indices.length)];
      inputs.data.set(rayValues(view, grid.offsets[pixel * 3], grid.offsets[pixel * 3 + 1]), i * 5);
      for (let c = 0; c < 4; c++) targets.data[i * 4 + c] = pixels[pixel * 4 + c] / 255;
    }
    return { inputs, targets };
  }

  return {
    captureRandom() {
      const view = orbitView(angles() * 360, Math.asin(2 * angles() - 1) * 180 / Math.PI);
      views[cursor++ % 24] = capture(view);
    },
    captureHoldout(index) { return capture(trainingView(index, 8)); },
    holdout(captures) { return batch(HOLDOUT_SIZE, captures, seededRandom(5159)); },
    batch() { return batch(BATCH_SIZE); },
  };
}
