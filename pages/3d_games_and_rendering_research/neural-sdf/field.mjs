import { Box3, Triangle } from '../models/flying-cars/previews/vendor/three.module.js';

export const REFERENCE_SIDE = 128;
export const PREVIEW_SIDES = [64, 96, 128];
export const DEFAULT_PREVIEW_SIDE = 64;
export const DISTANCE_BAND = 0.18;
export const voxelCenter = (index, side) => (index + 0.5) * 2 / side - 1;

function voxelize(triangles, side) {
  const surface = new Uint8Array(side ** 3);
  const triangle = new Triangle();
  const cell = new Box3();
  const size = 2 / side;
  const voxelIndex = value => Math.max(0, Math.min(side - 1, Math.floor((value + 1) / size)));
  for (let offset = 0; offset < triangles.length; offset += 9) {
    const { a, b, c } = triangle;
    a.fromArray(triangles, offset);
    b.fromArray(triangles, offset + 3);
    c.fromArray(triangles, offset + 6);
    const x0 = voxelIndex(Math.min(a.x, b.x, c.x)), x1 = voxelIndex(Math.max(a.x, b.x, c.x));
    const y0 = voxelIndex(Math.min(a.y, b.y, c.y)), y1 = voxelIndex(Math.max(a.y, b.y, c.y));
    const z0 = voxelIndex(Math.min(a.z, b.z, c.z)), z1 = voxelIndex(Math.max(a.z, b.z, c.z));
    for (let z = z0; z <= z1; z++) {
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          const index = x + side * (y + side * z);
          if (surface[index]) continue;
          cell.min.set(x * size - 1, y * size - 1, z * size - 1);
          cell.max.copy(cell.min).addScalar(size);
          if (cell.intersectsTriangle(triangle)) surface[index] = 1;
        }
      }
    }
  }
  return surface;
}

function expandOrContract(surface, side, radius, expand) {
  let input = surface;
  for (const stride of [1, side, side ** 2]) {
    for (let pass = 0; pass < radius; pass++) {
      const output = new Uint8Array(input.length);
      for (let i = 0; i < input.length; i++) {
        const coordinate = Math.floor(i / stride) % side;
        const left = coordinate > 0 ? input[i - stride] : 0;
        const right = coordinate < side - 1 ? input[i + stride] : 0;
        output[i] = expand ? left | input[i] | right : left & input[i] & right;
      }
      input = output;
    }
  }
  return input;
}

function fillInterior(shell, side) {
  const outside = new Uint8Array(shell.length);
  const queue = new Uint32Array(shell.length);
  const plane = side ** 2;
  let tail = 0;
  function visit(i) {
    if (shell[i] || outside[i]) return;
    outside[i] = 1;
    queue[tail++] = i;
  }
  visit(0);
  for (let head = 0; head < tail; head++) {
    const i = queue[head];
    const x = i % side;
    const y = Math.floor(i / side) % side;
    if (x > 0) visit(i - 1);
    if (x < side - 1) visit(i + 1);
    if (y > 0) visit(i - side);
    if (y < side - 1) visit(i + side);
    if (i >= plane) visit(i - plane);
    if (i < shell.length - plane) visit(i + plane);
  }
  return outside.map(value => 1 - value);
}

function squaredDistances(solid, side, seed) {
  const field = Float32Array.from(solid, value => value === seed ? 0 : 4 * side ** 2);
  const line = new Float32Array(side);
  const sites = new Int32Array(side);
  const breaks = new Float64Array(side + 1);
  for (const stride of [1, side, side ** 2]) {
    for (let base = 0; base < field.length; base++) {
      if (Math.floor(base / stride) % side !== 0) continue;
      for (let i = 0; i < side; i++) line[i] = field[base + i * stride];
      // Lower envelope of squared distance parabolas along this grid axis.
      let last = 0;
      sites[0] = 0;
      breaks[0] = -Infinity;
      breaks[1] = Infinity;
      for (let i = 1; i < side; i++) {
        let site = sites[last];
        let cross = (line[i] - line[site] + i * i - site * site) / (2 * (i - site));
        while (cross <= breaks[last]) {
          site = sites[--last];
          cross = (line[i] - line[site] + i * i - site * site) / (2 * (i - site));
        }
        sites[++last] = i;
        breaks[last] = cross;
        breaks[last + 1] = Infinity;
      }
      last = 0;
      for (let i = 0; i < side; i++) {
        while (breaks[last + 1] < i) last++;
        const site = sites[last];
        field[base + i * stride] = (i - site) ** 2 + line[site];
      }
    }
  }
  return field;
}

export function meshField(triangles, side = REFERENCE_SIDE) {
  const shell = voxelize(triangles, side);
  const radius = Math.max(1, Math.floor(side * 3 / 128));
  // Fill while panel seams are sealed, then restore the original surface scale.
  const sealed = fillInterior(expandOrContract(shell, side, radius, true), side);
  const solid = expandOrContract(sealed, side, radius, false);
  for (let i = 0; i < solid.length; i++) solid[i] |= shell[i];
  if (!solid.includes(0) || !solid.includes(1)) throw new Error('Could not extract a solid volume from the mesh.');
  const toSolid = squaredDistances(solid, side, 1);
  const toOutside = squaredDistances(solid, side, 0);
  return toSolid.map((distance, index) => {
    const cells = Math.sqrt(solid[index] ? toOutside[index] : distance) - 0.5;
    return cells * (solid[index] ? -2 : 2) / side;
  });
}

