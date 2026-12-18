import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const { side, periods, offset } = JSON.parse(readFileSync(new URL('./position_features_124.json', import.meta.url)));
const axis = Array.from({ length: side }, (_, i) => periods.flatMap(period => {
  const phase = 2 * Math.PI * (i + offset) / period;
  return [Math.sin(phase), Math.cos(phase)];
}));
const distance = (a, b) => Math.hypot(...a.map((x, i) => x - b[i]));
let minSeparation = Infinity;
let minNeighbor = Infinity;
let largestLocalChange = 0;

for (let i = 0; i < side; i++) {
  for (let j = i + 1; j < side; j++) {
    const separation = distance(axis[i], axis[j]);
    minSeparation = Math.min(minSeparation, separation);
    if (j === i + 1) {
      minNeighbor = Math.min(minNeighbor, separation);
      largestLocalChange = Math.max(largestLocalChange, distance(axis[i].slice(0, 2), axis[j].slice(0, 2)));
    }
  }
}
assert(minSeparation > 0.9, 'No two pixel or voxel coordinates should nearly collide');
assert(minNeighbor > 1.4, 'A one-cell move should activate the short periods');
assert(largestLocalChange < 0.05, 'A one-cell move should make a small change at the longest period');
assert(distance(axis[0].slice(0, 2), axis[63].slice(0, 2)) > 1.9, 'The grid ends should stay distinct');
assert(distance(axis[0].slice(2), axis[32].slice(2)) < 1e-12, 'The short periods repeat after 32 cells');
assert(distance(axis[0], axis[32]) > 1.4, 'The longest period resolves that repeat');

// Concatenating the same independent axis code preserves separations in XY and XYZ.
const pixel = (x, y) => [...axis[x], ...axis[y]];
const voxel = (x, y, z) => [...pixel(x, y), ...axis[z]];
assert(distance(pixel(9, 31), pixel(9, 32)) > 1.4);
assert(distance(voxel(25, 15, 14), voxel(25, 15, 46)) > 1.4);

// Identical mass and mean depth can hide different distributions from the old encoder.
const moments = (a, b) => axis[a].map((value, i) => (value + axis[b][i]) / 2);
const close = [30, 34];
const far = [28, 36];
assert(close[0] + close[1] === far[0] + far[1]);
const depthSeparation = distance(moments(...close), moments(...far));
assert(depthSeparation > 1, 'Depth moments should separate these equal-mass, equal-mean surfaces');
console.log(`All ${side * (side - 1) / 2} coordinate pairs checked. Minimum distance ${minSeparation.toFixed(3)}, ` +
  `one-cell distance ${minNeighbor.toFixed(3)}, depth-moment distance ${depthSeparation.toFixed(3)}.`);
