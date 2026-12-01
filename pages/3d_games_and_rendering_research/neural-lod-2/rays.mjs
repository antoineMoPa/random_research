export const CAPTURE_GRID = 192;
export const RAYS_PER_BATCH = 64;
export const FRAME_RADIUS = 1.08;
export const COMPONENTS = ['Px', 'Py', 'Pz', 'Dx', 'Dy', 'Dz'];
export const RAY_ENCODING = { SPHERE_ENTRY: 0, IMAGE_PLANE: 1, VIEW_PLANE: 2 };

const grids = new Map();
export function rayGrid(size) {
  if (!grids.has(size)) {
    const offsets = new Float32Array(size * size * 3);
    const pixels = [];
    for (let index = 0; index < size * size; index++) {
      const x = ((index % size + 0.5) * 2 / size - 1) * FRAME_RADIUS;
      const y = (1 - (Math.floor(index / size) + 0.5) * 2 / size) * FRAME_RADIUS;
      const depthSquared = 1 - x * x - y * y;
      if (depthSquared < 0) continue;
      offsets.set([x, y, Math.sqrt(depthSquared)], index * 3);
      pixels.push(index);
    }
    grids.set(size, { pixels: Uint32Array.from(pixels), offsets });
  }
  return grids.get(size);
}

export function orbitView(yaw, elevation) {
  const angle = yaw * Math.PI / 180;
  const tilt = elevation * Math.PI / 180;
  const sinYaw = Math.sin(angle), cosYaw = Math.cos(angle);
  const sinTilt = Math.sin(tilt), cosTilt = Math.cos(tilt);
  return {
    direction: [-sinYaw * cosTilt, -sinTilt, -cosYaw * cosTilt],
    right: [cosYaw, 0, -sinYaw],
    up: [-sinYaw * sinTilt, cosTilt, -cosYaw * sinTilt],
  };
}

export function trainingView(index, total) {
  const azimuth = (index * 137.50776405003785) % 360;
  const altitude = Math.asin(1 - 2 * (index + 0.5) / total) * 180 / Math.PI;
  return orbitView(azimuth, altitude);
}

export function writeEntryRay(ray, offset, { direction, right, up }, offsets, pixel) {
  const index = pixel * 3;
  const x = offsets[index], y = offsets[index + 1], depth = offsets[index + 2];
  // Intersect the parallel ray with the near hemisphere while keeping its
  // line and unit direction.
  for (let axis = 0; axis < 3; axis++) {
    ray[offset + axis] = x * right[axis] + y * up[axis] - depth * direction[axis];
    ray[offset + 3 + axis] = direction[axis];
  }
}

export function writeImagePlaneRay(ray, offset, _view, offsets, pixel) {
  const index = pixel * 3;
  ray[offset] = offsets[index];
  ray[offset + 1] = offsets[index + 1];
  ray.fill(0, offset + 2, offset + COMPONENTS.length);
}

export function writeViewPlaneRay(ray, offset, view, offsets, pixel) {
  writeImagePlaneRay(ray, offset, view, offsets, pixel);
  ray.set(view.direction, offset + 3);
}
