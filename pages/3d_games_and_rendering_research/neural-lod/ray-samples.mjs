import { seededRandom } from './network.mjs?v=11';
import {
  CAPTURE_GRID, COMPONENTS, RAYS_PER_BATCH, RAY_ENCODING, rayGrid, writeEntryRay, writeImagePlaneRay, writeViewPlaneRay,
} from './rays.mjs?v=10';

const captureGrid = rayGrid(CAPTURE_GRID);
const slots = COMPONENTS.length;
const channels = 4;
const rayWriters = {
  [RAY_ENCODING.SPHERE_ENTRY]: writeEntryRay,
  [RAY_ENCODING.IMAGE_PLANE]: writeImagePlaneRay,
  [RAY_ENCODING.VIEW_PLANE]: writeViewPlaneRay,
};

export function createRaySamples() {
  const inputs = { shape: [RAYS_PER_BATCH, slots], data: new Float32Array(RAYS_PER_BATCH * slots) };
  const targets = { shape: [RAYS_PER_BATCH, channels], data: new Float32Array(RAYS_PER_BATCH * channels) };
  const views = [];
  let random = seededRandom(72);
  let writeRay = writeEntryRay;

  return {
    get count() { return views.length; },
    clear() { views.length = 0; },
    reset(rayEncoding) {
      random = seededRandom(72);
      writeRay = rayWriters[rayEncoding] ?? writeEntryRay;
    },
    addView(buffer, camera) {
      const pixels = new Uint8ClampedArray(buffer);
      const hits = Uint16Array.from(captureGrid.pixels.filter(index => pixels[index * 4 + 3] >= 128));
      views.push({ pixels, hits, camera });
    },
    batch() {
      for (let sample = 0; sample < RAYS_PER_BATCH; sample++) {
        const view = views[Math.floor(random() * views.length)];
        const candidates = sample % 4 === 0 && view.hits.length ? view.hits : captureGrid.pixels;
        const index = candidates[Math.floor(random() * candidates.length)];
        writeRay(inputs.data, sample * slots, view.camera, captureGrid.offsets, index);
        for (let channel = 0; channel < channels; channel++) {
          targets.data[sample * channels + channel] = view.pixels[index * channels + channel] / 255;
        }
      }
      return { inputs, targets };
    },
  };
}
