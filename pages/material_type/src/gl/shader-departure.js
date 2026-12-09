// Departure board fragment shader, ported from dotmatrix-mockup.html: a matte black board, a table of character
// cells behind tinted slat windows (olive on the left to salmon on the right), slate dividers and row bars, square
// pixels that merge into solid strokes with a tight glow, and a front glass reflection. Lit pixels come from the
// built-in 5×7 font (uPixels), not from the box's font. Outside the board a box pass only lays its drop shadow.
// The mockup's sliders are baked in at their defaults.
import { DEPARTURE } from "../signs.js";
const f = (v) => v.toFixed(4);
export const DEPARTURE_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uPixels;         // R8: per cell six texel columns (five glyph columns, then "cell has ink"), seven rows per line
uniform vec2 uResolution;
uniform vec4 uBoard;               // board face, x0 y0 x1 y1 device px
uniform vec4 uTable;               // table of cells, x0 y0 x1 y1 device px
uniform vec2 uOrigin;              // top-left of pixel (0, 0) of cell 0, line 0, device px
uniform float uPitch;              // pixel pitch, device px
uniform int uColumns;
uniform int uRows;
uniform vec3 uHue;
uniform vec2 uToLight;
uniform float uShadowReach;        // device px
out vec4 outColor;

const float CELL_GAP = ${f(DEPARTURE.cellGap)}, ROW_GAP = ${f(DEPARTURE.rowGap)};
const float PIXEL_SIZE = 1.0, CORNER = 0.03, SEAM = 0.06, GLOW = 0.7, GLOW_RADIUS = 0.32, SLATS = 1.0, REFLECTION = 1.0;

float hashCell(vec2 c) { return fract(sin(dot(c, vec2(127.1, 311.7))) * 43758.5453); }
float sampleSmoothNoise(vec2 x) {
  vec2 i = floor(x), f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hashCell(i), hashCell(i + vec2(1, 0)), f.x), mix(hashCell(i + vec2(0, 1)), hashCell(i + vec2(1, 1)), f.x), f.y);
}
float measureRoundRect(vec2 p, vec4 r, float radius) {
  vec2 c = 0.5 * (r.xy + r.zw), h = 0.5 * (r.zw - r.xy) - radius;
  vec2 q = abs(p - c) - h;
  return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
}
// Board-relative position: 0..1 across and down the board.
vec2 measureBoardUv(vec2 p) { return (p - uBoard.xy) / max(vec2(1.0), uBoard.zw - uBoard.xy); }

// Is pixel q (0..4, 0..6) of a cell lit.
float readPixelLit(float row, float cell, vec2 q) {
  return texelFetch(uPixels, ivec2(int(cell) * 6 + int(q.x), int(row) * 7 + int(q.y)), 0).r;
}
float readCellInk(float row, float cell) {
  if (cell < 0.0 || cell >= float(uColumns)) return 0.0;
  return texelFetch(uPixels, ivec2(int(cell) * 6 + 5, int(row) * 7), 0).r;
}

// Light from one character cell's pixels at grid position g. The lit pixels are near-square boxes that touch, so a
// stroke is their union: nearest keeps the smallest box distance (pixel units, negative inside) over the 3×3
// neighbourhood, and the face and glow both follow that one distance (one band around the stroke, no per-pixel dots).
void measureCellLight(float row, float cell, vec2 g, inout float nearest, inout float grain, inout float seam) {
  if (cell < 0.0 || cell >= float(uColumns)) return;
  float stride = 5.0 + CELL_GAP;
  vec2 local = vec2(g.x - cell * stride, g.y);
  vec2 pix = clamp(floor(local), vec2(-1.0), vec2(5.0, 7.0));
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec2 q = pix + vec2(dx, dy);
      if (q.x < 0.0 || q.x > 4.0 || q.y < 0.0 || q.y > 6.0) continue;
      if (readPixelLit(row, cell, q) < 0.5) continue;
      // A square a hair wider than its pitch, so neighbours overlap and merge; corners rounded by 3% of a pixel.
      vec2 d = abs(local - q - 0.5) - (0.5 * PIXEL_SIZE + 0.02 - CORNER);
      float box = length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - CORNER;
      if (box < nearest) {
        nearest = box;
        grain = hashCell(q + vec2(cell * 7.0, row * 13.0));
        // Seam: the diffuser is a touch darker on the line where two pixels meet (a faint line, not a gap).
        vec2 f = abs(local - q - 0.5);
        // Fades out on small boards, where it would alias into a grid.
        seam = 1.0 - SEAM * smoothstep(4.0, 10.0, uPitch) * smoothstep(0.44, 0.5, max(f.x, f.y));
      }
    }
  }
}

// The unlit window of one character cell: a colour filter over five vertical strips, lighter at the top, darker at its
// edges, with fine plastic striations. Behind a lit character it reads dark brown.
vec3 measureSlatColour(vec2 local, float cell, float row, vec2 p, out float window) {
  vec2 lo = vec2(-0.55, -0.65), hi = vec2(5.55, 7.65);
  float aa = 1.0 / uPitch;
  vec2 inside2 = min(local - lo, hi - local);
  float edge = min(inside2.x, inside2.y);
  window = smoothstep(-aa, aa, edge);
  if (window <= 0.0) return vec3(0.0);
  float across = (p.x - uTable.x) / max(1.0, uTable.z - uTable.x);
  float u = across + 0.18 * (sampleSmoothNoise(vec2(cell * 0.35, row * 1.7)) - 0.5);
  vec3 olive = vec3(0.29, 0.32, 0.03), salmon = vec3(0.58, 0.39, 0.36);
  vec3 tint = mix(olive, salmon, smoothstep(0.3, 0.75, u));
  float t = clamp(local.y / 7.0, 0.0, 1.0);
  float vertical = 1.15 - 0.4 * t;
  float strip = fract(local.x);
  float seam = 1.0 - 0.18 * smoothstep(0.09, 0.0, min(strip, 1.0 - strip)) * step(0.5, local.x) * step(local.x, 4.5);
  float striation = 1.0 + 0.06 * (sampleSmoothNoise(vec2(local.x * 9.0 + cell * 13.0, 0.5)) - 0.5) + 0.04 * (hashCell(vec2(floor(local.x * 6.0), cell)) - 0.5);
  float inner = mix(0.45, 1.0, smoothstep(0.0, 0.45, edge));
  float falloff = 0.82 + 0.3 * sampleSmoothNoise(measureBoardUv(p) * vec2(4.0, 3.0) + 1.7);
  vec3 c = tint * vertical * seam * striation * inner * falloff;
  c += tint * 0.35 * smoothstep(0.12, 0.0, abs(local.y - lo.y - 0.08)) * step(lo.x + 0.1, local.x) * step(local.x, hi.x - 0.1);
  c += vec3(0.06, 0.065, 0.07) * exp(-pow((t - 0.14) / 0.1, 2.0)) * inner;
  float ink = readCellInk(row, cell);
  c = mix(c, (0.35 * tint + vec3(0.07, 0.055, 0.035)) * vertical * seam * inner, 0.85 * ink);
  return c * window;
}

// The frame between windows: dark slate dividers; the row bars are raised, lit along their top edge, shadowed below.
vec3 measureDividerColour(vec2 local, float cell, vec2 p) {
  vec3 slate = vec3(0.15, 0.18, 0.2);
  float t = 0.5;
  float bar = 0.0;
  if (local.y > 7.65) { t = (local.y - 7.65) / (ROW_GAP - 1.3); bar = 1.0; }
  if (local.y < -0.65) { t = (local.y + ROW_GAP - 0.65) / (ROW_GAP - 1.3); bar = 1.0; }
  t = clamp(t, 0.0, 1.0);
  vec3 c = slate * (0.9 + 0.2 * sampleSmoothNoise(p / (3.0 * uPitch)));
  if (bar > 0.5) {
    c *= 1.1 + 0.25 * (1.0 - t);
    c += vec3(0.09, 0.1, 0.11) * smoothstep(0.12, 0.03, abs(t - 0.1));
    c *= mix(1.0, 0.45, smoothstep(0.7, 1.0, t));
  } else {
    float x = local.x - 5.55;
    float w = CELL_GAP - 1.1;
    c *= 0.85 + 0.3 * smoothstep(0.0, 0.5 * w, x) * smoothstep(w, 0.5 * w, x);
    if (mod(cell + 1.0, 4.0) < 0.5) c += vec3(0.05, 0.055, 0.06) * smoothstep(0.16, 0.04, abs(x - 0.5 * w));
  }
  return c;
}

void main() {
  vec2 p = vec2(gl_FragCoord.x, uResolution.y - gl_FragCoord.y);
  float radius = 0.8 * uPitch;
  float b = measureRoundRect(p, uBoard, radius);
  float ds = measureRoundRect(p + uToLight * 0.15 * uShadowReach, uBoard, radius);
  float soft = 1.0 - smoothstep(-0.2 * uShadowReach, uShadowReach, ds);
  vec4 around = vec4(0.0, 0.0, 0.0, 0.5 * soft * soft);
  float onBoard = smoothstep(0.75, -0.75, b);
  if (onBoard <= 0.0) { outColor = around; return; }

  // Matte black face: fine grain, a slight lift toward the lit top, a soft rim where the bezel turns.
  vec2 uv = measureBoardUv(p);
  vec3 col = vec3(0.02, 0.021, 0.023) * (1.15 - 0.3 * uv.y) + (hashCell(floor(p)) - 0.5) * 0.008;
  col += vec3(0.05, 0.052, 0.056) * smoothstep(-0.9 * uPitch, -0.1 * uPitch, b) * (0.5 + 0.5 * max(0.0, -uToLight.y));
  bool inTable = p.x >= uTable.x && p.x <= uTable.z && p.y >= uTable.y && p.y <= uTable.w;

  float nearest = 1e4, grain = 0.5, seam = 1.0;
  float rowStride = 7.0 + ROW_GAP, stride = 5.0 + CELL_GAP;
  float row = floor(((p.y - uOrigin.y) / uPitch + 0.5 * ROW_GAP) / rowStride);
  if (row >= 0.0 && row < float(uRows)) {
    vec2 g = (p - uOrigin) / uPitch - vec2(0.0, row * rowStride);
    float cell = floor(g.x / stride);
    vec2 local = vec2(g.x - cell * stride, g.y);
    if (inTable) {
      float window;
      vec3 slat = measureSlatColour(local, cell, row, p, window);
      vec3 frame = measureDividerColour(local, cell, p);
      col = mix(frame, slat * SLATS, window);
    }
    measureCellLight(row, cell, g, nearest, grain, seam);
    float side = local.x < 0.5 * stride ? cell - 1.0 : cell + 1.0;
    measureCellLight(row, side, g, nearest, grain, seam);
  }
  // Lit pixels: flat, matte light through a diffuser, faint per-pixel variation; a tight glow around the stroke as a
  // whole, warmer as it fades.
  float aa = 1.0 / uPitch;
  float cover = smoothstep(aa, -aa, nearest);
  float outside = max(nearest, 0.0);
  float glow = exp(-outside * outside / (GLOW_RADIUS * GLOW_RADIUS));
  float diffuser = 0.95 + 0.08 * grain + 0.05 * (sampleSmoothNoise(p / 2.2) - 0.5);
  vec3 litFace = uHue * diffuser * seam;
  vec3 warm = uHue * vec3(1.0, 0.62, 0.45);
  col = mix(col, litFace, cover);
  col += warm * GLOW * glow * (1.0 - cover) * 0.75;

  // Front glass: fresnel rising toward the top, two ceiling lights stretched by the tilt, a faint blurry room.
  float fres = 0.012 + 0.05 * pow(1.0 - clamp(uv.y, 0.0, 1.0), 3.0);
  vec2 l1 = (uv - vec2(0.34, 0.16)) / vec2(0.2, 0.035), l2 = (uv - vec2(0.78, 0.3)) / vec2(0.16, 0.03);
  float lights = 0.08 * exp(-dot(l1, l1)) + 0.06 * exp(-dot(l2, l2));
  float room = 0.015 * sampleSmoothNoise(uv * vec2(3.0, 6.0) + 4.0);
  col += vec3(0.85, 0.9, 0.95) * (fres + lights + room) * REFLECTION;
  outColor = mix(around, vec4(clamp(col, 0.0, 1.0), 1.0), onBoard);
}
`;
