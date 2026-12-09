// Letterboard fragment shader, ported from letterboard-mockup.html: a fluted polycarbonate panel with seams, rail
// notches and orange peel, aluminium rails every pitch, clear tiles carrying moulded letters (the box's distance
// field), their shadows, grime and scratches, sun glare. Lit (uNight = 1), fluorescent tubes shine through the panel
// and the letters stand out as silhouettes, or glow in their colour. Drawn as a box pass: outside the slab it only
// lays the slab's drop shadow (or, lit, a faint spill of light) over what is under it.
// The mockup's sliders are baked in at their defaults. Its scale (mm) is that of a real 8 in track, from uPitch.
import { LETTERBOARD, MAX_TILES_PER_ROW } from "../signs.js";
const f = (v) => v.toFixed(4);
export const LETTERBOARD_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uSdf;            // the letters' signed distance field, device px, positive inside
uniform vec2 uSdfOrigin;
uniform vec2 uSdfSize;
uniform highp sampler2D uTiles;    // RGBA32F: per rail row, texel 0 = tile count, texel i = (x0, x1, seed) device px
uniform vec2 uResolution;
uniform vec4 uFace;                // fluted face, x0 y0 x1 y1 device px
uniform float uFrame;              // frame width around it, device px
uniform float uPitch;              // rail pitch, device px
uniform float uRail0;              // centre of the rail above the first row, device px (y down)
uniform int uRowCount;
uniform vec3 uLetterAlbedo;
uniform vec3 uLetterWall;
uniform vec3 uLetterGlow;          // light the letters let through when the panel is lit
uniform int uNight;                // 1: the panel is lit from inside
uniform vec2 uToLight;
uniform float uShadowReach;        // device px
out vec4 outColor;

const float RIB_WIDTH = 0.34;      // flute width, in pitches
const float RAIL_BAND = ${f(LETTERBOARD.railBand)};
const float RIB = 1.0, SHADOW = 1.0, TILE_EDGE = 1.0, DIRT = 1.0, GLARE = 1.0, SUN_LEVEL = 1.0, BACKLIGHT = 1.0;

float uK;                          // device px per mm of a real letterboard
vec3 SUN;                          // toward the light: the app's light direction, in front (x right, y down, z out)

float hashPoint(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
float sampleValueNoise(vec2 p) {
  vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hashPoint(i), hashPoint(i + vec2(1, 0)), u.x), mix(hashPoint(i + vec2(0, 1)), hashPoint(i + vec2(1, 1)), u.x), u.y);
}
float sampleFractalNoise(vec2 p) {
  float a = 0.5, s = 0.0;
  for (int i = 0; i < 5; i++) { s += a * sampleValueNoise(p); p = p * 2.03 + 17.1; a *= 0.5; }
  return s;
}

float sampleLetterDistance(vec2 p) {
  vec2 uv = (p - uSdfOrigin) / uSdfSize;
  if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) return -1e4;
  return texture(uSdf, uv).r;
}
vec2 measureLetterSlope(vec2 p) {
  return vec2(sampleLetterDistance(p + vec2(1, 0)) - sampleLetterDistance(p - vec2(1, 0)), sampleLetterDistance(p + vec2(0, 1)) - sampleLetterDistance(p - vec2(0, 1))) * 0.5;
}
// Signed distance to a rectangle with rounded corners (positive outside).
float measureRoundRect(vec2 p, vec4 r, float radius) {
  vec2 c = 0.5 * (r.xy + r.zw), h = 0.5 * (r.zw - r.xy) - radius;
  vec2 q = abs(p - c) - h;
  return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
}
// 0 at the face's left edge, 1 at its right: the glare field drifts across the sign.
float measureAcrossFace(vec2 p) { return (p.x - uFace.x) / max(1.0, uFace.z - uFace.x); }

// Distance below the rail centre above p (0..pitch) and the row index.
vec2 measureRowCoordinate(vec2 p) { float t = (p.y - uRail0) / uPitch; return vec2(fract(t) * uPitch, floor(t)); }
// Signed distance to the nearest rail centre (negative above it).
float measureRailOffset(vec2 p) { float y = measureRowCoordinate(p).x; return y < 0.5 * uPitch ? y : y - uPitch; }

// Seam valleys: x offset from the nearest seam (0 on it), device px.
float measureSeamOffset(vec2 p) { float w = RIB_WIDTH * uPitch; return mod(p.x - uFace.x + 0.5 * w, w) - 0.5 * w; }
// 1 right under a rail, where the seam opens into a dark V notch; fades down the flute.
float measureRailNotch(vec2 p) {
  float below = measureRailOffset(p) - 0.5 * RAIL_BAND * uPitch;
  return below > 0.0 ? exp(-below / (0.07 * uPitch)) : 0.5 * exp(below / (0.02 * uPitch));
}
// Panel height: a gently barrelled flute, a soft valley at each seam with a thin weld ridge at its bottom, widening
// and deepening into a notch under each rail.
float measurePanelHeight(vec2 p) {
  float w = RIB_WIDTH * uPitch;
  float x = measureSeamOffset(p);
  float notch = measureRailNotch(p);
  float sigma = w * (0.11 + 0.10 * notch);
  float valley = exp(-(x * x) / (sigma * sigma));
  float rx = x - 0.3 * sigma;
  float ridge = exp(-(rx * rx) / (0.04 * sigma * sigma));
  float xn = x / (0.5 * w);
  float crest = 1.0 - 0.35 * xn * xn;
  return crest - valley * (0.8 + 1.4 * notch) + 0.4 * ridge * (1.0 - notch);
}
// Orange peel of extruded polycarbonate: a small random tilt of the normal, ~2 mm wavelength.
vec2 measureOrangePeel(vec2 p) {
  vec2 q = p / max(1.3, 2.0 * uK);
  return vec2(sampleValueNoise(q) - 0.5, sampleValueNoise(q + 31.7) - 0.5);
}
vec3 measurePanelNormal(vec2 p) {
  float depth = RIB_WIDTH * uPitch * 0.035 * RIB;
  float hx = measurePanelHeight(p + vec2(1, 0)) - measurePanelHeight(p - vec2(1, 0));
  float hy = measurePanelHeight(p + vec2(0, 1)) - measurePanelHeight(p - vec2(0, 1));
  vec2 slope = clamp(vec2(hx, hy) * 0.5 * depth, -2.5, 2.5) + 0.07 * measureOrangePeel(p);
  return normalize(vec3(-slope, 1.0));
}
// Fine wiping scratches, mostly horizontal: one per 60 mm cell, on about half the cells.
float measureScratch(vec2 p) {
  float cell = 60.0 * uK;
  vec2 c = floor(p / cell);
  float best = 0.0;
  for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
    vec2 id = c + vec2(i, j);
    if (hashPoint(id * 1.7 + 3.1) < 0.5) continue;
    vec2 o = (id + vec2(hashPoint(id + 9.2), hashPoint(id + 4.4))) * cell;
    float ang = (hashPoint(id + 7.7) - 0.5) * 0.5;
    vec2 dir = vec2(cos(ang), sin(ang));
    vec2 d = p - o;
    float len = cell * (0.5 + 1.3 * hashPoint(id + 2.3));
    float across = abs(dot(d, vec2(-dir.y, dir.x)));
    float fade = 1.0 - smoothstep(0.3 * len, 0.5 * len, abs(dot(d, dir)));
    best = max(best, (1.0 - smoothstep(0.2, 0.8, across)) * fade * (0.4 + 0.6 * hashPoint(id + 5.5)));
  }
  return best;
}

// The tile under p: its rectangle (device px) and seed. Tiles sit between two rails, sorted left to right.
bool findTileAt(vec2 p, out vec4 rect, out float seed) {
  float row = floor((p.y - uRail0) / uPitch);
  if (row < 0.0 || row >= float(uRowCount)) return false;
  float half_ = 0.5 * RAIL_BAND * uPitch;
  float y0 = uRail0 + row * uPitch + half_, y1 = uRail0 + (row + 1.0) * uPitch - half_;
  if (p.y < y0 || p.y >= y1) return false;
  int r = int(row);
  int count = int(texelFetch(uTiles, ivec2(0, r), 0).r);
  for (int i = 0; i < ${MAX_TILES_PER_ROW}; i++) {
    if (i >= count) break;
    vec4 t = texelFetch(uTiles, ivec2(i + 1, r), 0);
    if (p.x < t.x) break;
    if (p.x < t.y) { rect = vec4(t.x, y0, t.y, y1); seed = t.z; return true; }
  }
  return false;
}
bool isOnTile(vec2 p) { vec4 r; float s; return findTileAt(p, r, s); }
float measureTileEdgeDistance(vec2 p, vec4 t) { return min(min(p.x - t.x, t.z - p.x), min(p.y - t.y, t.w - p.y)); }

// Soft shadow of the letters (raised ~5 mm off the panel) cast away from the sun.
float measureLetterShadow(vec2 p) {
  vec2 away = -normalize(SUN.xy) * 4.0 * uK;
  float blur = 4.0 * uK + 1.0;
  return clamp(sampleLetterDistance(p - away) / blur + 0.5, 0.0, 1.0);
}
// Small shadow of the tiles themselves (they stand ~2 mm off the flutes).
float measureTileShadow(vec2 p) {
  vec2 away = -normalize(SUN.xy) * 2.0 * uK;
  return isOnTile(p - away) ? 1.0 : 0.0;
}

// Rail profile: .x = coverage, .y = vertical normal tilt, .z = dark line, .w = -1 lip .. 1 bottom.
vec4 measureRailProfile(vec2 p) {
  float half_ = 0.5 * RAIL_BAND * uPitch;
  float dy = measureRailOffset(p);
  float cover = 1.0 - smoothstep(half_ - 1.2, half_ + 1.2, abs(dy));
  float t = dy / half_;
  float tilt = -0.9 * (1.0 - smoothstep(-0.75, -0.35, t)) + 0.7 * smoothstep(0.45, 0.8, t);
  float line = smoothstep(0.62, 0.8, t);
  return vec4(cover, tilt, line, t);
}

// Blown-out glare blobs where the sun hits the rail lips: soft, stretched along the rail, spilling past it.
float measureRailGlare(vec2 p) {
  float w = RIB_WIDTH * uPitch;
  float row = floor((p.y - uRail0) / uPitch + 0.5);
  float yLip = uRail0 + row * uPitch - 0.15 * RAIL_BAND * uPitch;
  float best = 0.0;
  for (int i = -1; i <= 1; i++) {
    float cell = floor((p.x - uFace.x) / (1.5 * w)) + float(i);
    vec2 id = vec2(cell, row);
    float cx = uFace.x + (cell + 0.2 + 0.6 * hashPoint(id + 1.3)) * 1.5 * w;
    float chance = hashPoint(id + 8.1) * (0.35 + smoothstep(0.3, 1.0, measureAcrossFace(vec2(cx, 0.0))));
    if (chance < 0.62) continue;
    vec2 r = vec2(0.14 + 0.12 * hashPoint(id + 3.7), 0.065) * uPitch;
    vec2 d = (p - vec2(cx, yLip)) / r;
    best = max(best, exp(-2.5 * pow(dot(d, d), 1.4)) * (0.7 + 0.3 * hashPoint(id + 6.6)));
  }
  return best;
}
// Sun glare field: stronger toward the right, broken into blotches.
float measureGlareField(vec2 p) {
  return smoothstep(0.35, 1.05, measureAcrossFace(p)) * (0.4 + 0.9 * sampleFractalNoise(p / (uK * 220.0)));
}

vec3 shadeDaylightPanel(vec2 p, out float h) {
  vec3 n = measurePanelNormal(p);
  h = measurePanelHeight(p);
  vec3 L = normalize(SUN), V = vec3(0, 0, 1), H = normalize(L + V);
  float diffuse = max(dot(n, L), 0.0);
  vec3 base = vec3(0.845, 0.865, 0.89);
  float cavity = smoothstep(-1.2, 0.7, h);
  vec3 col = base * (0.5 + 0.38 * diffuse * SUN_LEVEL) * mix(0.72, 1.0, cavity) + base * 0.08 * cavity;
  float fres = pow(1.0 - max(n.z, 0.0), 3.0);
  vec3 sky = vec3(0.80, 0.86, 0.95);
  col += sky * (0.35 * fres) * cavity;
  float w = RIB_WIDTH * uPitch, x = measureSeamOffset(p), notch = measureRailNotch(p);
  float band = exp(-pow(x / (0.085 * w), 4.0));
  float ridgeLine = exp(-pow((x + 0.02 * w) / (0.018 * w), 2.0));
  float notchBlob = exp(-pow(x / (0.11 * w), 2.0)) * notch;
  col *= 1.0 - min(RIB, 1.5) * (0.14 * band + 0.38 * notchBlob);
  col += min(RIB, 1.5) * 0.06 * ridgeLine * (1.0 - notch);
  float field = measureGlareField(p);
  float sheen = pow(max(dot(n, H), 0.0), 6.0);
  col += GLARE * vec3(0.06) * sheen * (0.4 + field);
  float glint = pow(max(dot(n, H), 0.0), 160.0);
  col += GLARE * glint * (0.15 + 1.6 * field) * smoothstep(0.45, 0.75, sampleFractalNoise(p / (uK * 25.0)));
  col += GLARE * 0.08 * field;
  col += 0.02 * measureScratch(p) * (0.2 + field);
  return col;
}

vec3 shadeRail(vec4 rail, bool night) {
  vec3 n = normalize(vec3(0.0, rail.y, 1.0));
  float lit = max(dot(n, normalize(SUN)), 0.0);
  if (night) return vec3(0.05, 0.055, 0.06) * (0.7 + 0.8 * max(-n.y, 0.0)) * (1.0 - 0.6 * rail.z);
  vec3 col = vec3(0.78, 0.80, 0.83) * (0.74 + 0.26 * lit * SUN_LEVEL);
  col *= 1.0 - 0.12 * exp(-pow((rail.w + 0.85) / 0.15, 2.0));
  col = mix(col, vec3(0.55, 0.57, 0.6), rail.z * 0.6);
  return col;
}

// Moulded letter: a crisp face with a thin rounded edge (~0.6 mm bevel), matte plastic with a soft sheen.
vec3 shadeLetter(vec2 p, float s, bool night, float backlight, float tileSeed) {
  vec2 g = measureLetterSlope(p);
  float radius = 0.6 * uK + 0.8;
  float a = clamp(s / radius, 0.0, 1.0);
  float dh = (1.0 - a) / max(sqrt(1.0 - (1.0 - a) * (1.0 - a)), 0.25);
  vec2 micro = vec2(hashPoint(floor(p)) - 0.5, hashPoint(floor(p) + 7.3) - 0.5) * 0.02;
  vec3 n = normalize(vec3(-g * dh * 1.4 + micro, 1.0));
  float mottle = sampleFractalNoise(p / (uK * 14.0));
  vec3 albedo = uLetterAlbedo * (0.95 + 0.1 * mottle);
  if (night) return uLetterGlow * backlight * (0.75 + 0.25 * a) + vec3(0.02) * (1.0 - a) * max(-n.y, 0.0);
  vec3 L = normalize(SUN), H = normalize(L + vec3(0, 0, 1));
  float diffuse = max(dot(n, L), 0.0);
  float fres = 0.04 + 0.5 * pow(1.0 - max(n.z, 0.0), 4.0);
  vec3 sky = vec3(0.55, 0.6, 0.72);
  float sheen = pow(max(dot(n, H), 0.0), 9.0) * (0.6 + 0.5 * mottle);
  float face = (0.4 + 0.6 * tileSeed) * (0.6 + 0.4 * smoothstep(1.0, 0.0, fract((p.y - uRail0) / uPitch)));
  return albedo * (0.45 + 0.75 * diffuse * SUN_LEVEL) + sky * (fres * 0.32 + 0.035 * face) + vec3(0.05, 0.055, 0.065) * sheen * SUN_LEVEL;
}

// The aluminium frame around the face: a dark anodised extrusion, a lit bevel on the side facing the light.
vec3 shadeFrame(vec2 p, float outside, bool night) {
  float t = clamp(outside / uFrame, 0.0, 1.0);
  vec3 c = vec3(0.07, 0.07, 0.075) + vec3(0.18) * (1.0 - smoothstep(0.0, 0.12, t)) + vec3(0.04) * smoothstep(0.5, 1.0, t);
  vec2 centre = 0.5 * (uFace.xy + uFace.zw), half_ = 0.5 * (uFace.zw - uFace.xy);
  vec2 q = p - centre, inset = half_ - abs(q);
  vec2 outward = inset.x < inset.y ? vec2(sign(q.x), 0.0) : vec2(0.0, sign(q.y));
  c += vec3(0.16) * max(0.0, dot(outward, uToLight)) * smoothstep(0.45, 0.85, t) * (1.0 - smoothstep(0.9, 1.0, t));
  if (night) return c * 0.35 + vec3(0.25, 0.27, 0.3) * (1.0 - smoothstep(0.0, 0.25, t));
  return c;
}

vec3 shadeFace(vec2 p, bool night) {
  vec2 row = measureRowCoordinate(p);
  float backlight = 0.0;
  float h;
  vec3 col;
  if (night) {
    // Fluorescent tubes behind the face, one per two rows; flutes lens the light into vertical bands.
    h = measurePanelHeight(p);
    float tubes = 0.8 + 0.2 * cos(6.28318 * (p.y - uRail0 - 0.5 * uPitch) / (2.0 * uPitch));
    float inset = min(min(p.x - uFace.x, uFace.z - p.x), min(p.y - uFace.y, uFace.w - p.y));
    float edge = smoothstep(0.0, 0.9 * uPitch, inset);
    backlight = BACKLIGHT * tubes * (0.65 + 0.35 * edge);
    float lens = clamp(0.8 + 0.2 * h, 0.35, 1.1);
    col = vec3(0.92, 0.96, 1.0) * 1.6 * backlight * mix(1.0, lens, min(RIB, 1.5));
  } else {
    col = shadeDaylightPanel(p, h);
  }

  // Ageing: blotchy grime, dust settling on the bottom of each cell, a few specks.
  float dirt = sampleFractalNoise(p / (uK * 70.0));
  float settle = smoothstep(0.55, 0.95, row.x / uPitch) * sampleFractalNoise(p / (uK * 18.0) + 5.0);
  float speck = step(0.9993, hashPoint(floor(p / max(1.0, 1.2 * uK))));
  float below = measureRailOffset(p) - 0.5 * RAIL_BAND * uPitch;
  float streak = below > 0.0 ? smoothstep(0.55, 0.85, sampleValueNoise(vec2(p.x / (uK * 10.0), p.y / (uK * 400.0)))) * exp(-below / (0.35 * uPitch)) : 0.0;
  float grime = DIRT * (0.06 * dirt + 0.08 * settle + 0.18 * speck + 0.07 * streak);
  col *= 1.0 - grime;
  col = mix(col, col * vec3(1.02, 0.97, 0.88), clamp(DIRT * 0.35 * dirt, 0.0, 1.0));

  // Rail band over the flutes, with a shadow line under it.
  vec4 rail = measureRailProfile(p);
  float dyRail = measureRailOffset(p);
  float half_ = 0.5 * RAIL_BAND * uPitch;
  float underRail = smoothstep(half_ + 3.5 * uK, half_, dyRail) * step(0.0, dyRail);
  if (!night) col *= 1.0 - 0.22 * underRail * SUN_LEVEL;

  vec4 t;
  float seed;
  bool onTile = findTileAt(p, t, seed);
  float s = sampleLetterDistance(p);
  if (onTile) {
    float e = measureTileEdgeDistance(p, t);
    if (night) {
      col *= 0.88;
      col *= 1.0 - TILE_EDGE * 0.22 * (1.0 - smoothstep(0.5, 1.8, e));
      col *= 1.0 + TILE_EDGE * 0.10 * (1.0 - smoothstep(1.8, 4.0, e)) * smoothstep(1.0, 1.8, e);
    } else {
      // Clear 3 mm sheet: lifts the panel a little; its cut edge is a thin band, lit on the sun side, dark on the other.
      col = mix(col, vec3(0.86, 0.875, 0.89) * (0.72 + 0.3 * SUN_LEVEL), 0.16);
      float cut = 1.0 - smoothstep(1.2 * uK + 0.6, 1.8 * uK + 1.0, e);
      vec2 toEdge = vec2(p.x - t.x < t.z - p.x ? -1.0 : 1.0, p.y - t.y < t.w - p.y ? -1.0 : 1.0);
      bool vertical = min(p.x - t.x, t.z - p.x) < min(p.y - t.y, t.w - p.y);
      float facing = dot(vertical ? vec2(toEdge.x, 0.0) : vec2(0.0, toEdge.y), normalize(SUN.xy));
      col = mix(col, facing > 0.0 ? vec3(0.95, 0.96, 0.97) : col * 0.75, TILE_EDGE * cut * 0.2);
    }
  } else if (!night) {
    col *= 1.0 - 0.12 * SHADOW * measureTileShadow(p);
  }
  float occlusion = smoothstep(-5.0 * uK - 2.0, 0.0, s);
  float outsideLetter = 1.0 - clamp(s + 0.5, 0.0, 1.0);
  if (!night) col *= 1.0 - outsideLetter * (1.0 - (1.0 - 0.30 * SHADOW * measureLetterShadow(p)) * (1.0 - 0.10 * SHADOW * occlusion));

  // Rails sit in front of the panel and the tile clips.
  if (rail.x > 0.0) col = mix(col, shadeRail(rail, night), rail.x);
  if (!night) col = mix(col, vec3(1.0), clamp(GLARE * 1.8 * measureRailGlare(p), 0.0, 1.0));

  // Letters, clipped to their tile. Each letter's 3 mm moulded side wall shows as a thin band on the side away from
  // the light.
  if (onTile) {
    vec2 wallShift = normalize(SUN.xy) * (1.8 * uK + 0.5);
    float wallS = sampleLetterDistance(p + vec2(-wallShift.x, 0.3 * uK));
    float wall = clamp(wallS + 0.5, 0.0, 1.0) * (1.0 - clamp(s + 0.5, 0.0, 1.0)) * (1.0 - rail.x);
    col = mix(col, night ? col * 0.15 : uLetterWall, wall * 0.9);
    float cover = clamp(s + 0.5, 0.0, 1.0) * (1.0 - rail.x);
    if (cover > 0.0) col = mix(col, shadeLetter(p, s, night, backlight, seed), cover);
  }
  return col;
}

void main() {
  vec2 p = vec2(gl_FragCoord.x, uResolution.y - gl_FragCoord.y);
  uK = uPitch / ${f(LETTERBOARD.realPitchMm)};
  SUN = normalize(vec3(0.75 * uToLight, 0.66));
  bool night = uNight == 1;
  vec4 slab = uFace + vec4(-uFrame, -uFrame, uFrame, uFrame);
  float radius = 0.5 * uFrame;
  float d = measureRoundRect(p, slab, radius);

  // Around the slab: its soft drop shadow on what is under it, or, lit, a faint cool spill of light.
  vec4 around;
  if (night) {
    float spill = exp(-max(d, 0.0) / (0.35 * uShadowReach));
    around = vec4(0.85, 0.92, 1.0, 0.22 * spill);
  } else {
    float ds = measureRoundRect(p + uToLight * 0.12 * uShadowReach, slab, radius);
    float soft = 1.0 - smoothstep(-0.2 * uShadowReach, uShadowReach, ds);
    around = vec4(0.0, 0.0, 0.0, 0.42 * soft * soft);
  }
  float coverage = clamp(0.5 - d, 0.0, 1.0);
  if (coverage <= 0.0) { outColor = around; return; }

  float outside = measureRoundRect(p, uFace, 0.0);
  vec3 col = outside > 0.0 ? shadeFrame(p, outside, night) : shadeFace(p, night);
  if (night) col = vec3(1.0) - exp(-col * 1.7);
  outColor = mix(around, vec4(col, 1.0), coverage);
}
`;
