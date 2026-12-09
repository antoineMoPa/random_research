// Fragment shader, drawn in passes: the backdrop first (uLayerCount = 0), then one pass per text box blended over it.
// A box pass reads the box's signed distance field (device px), cuts each layer at its offset (letters, back plate),
// builds a height (thickness, edge roll, brick mortar, wood grain, metal brushing) and lights it: relief, sheen,
// metal reflections, cast shadow, ambient occlusion. Around its letters it only darkens (shadow), elsewhere it is clear.
// Light materials (neon, LED flex) and the backlight halo: gl/shader-light.ts.
import { LIGHT_GLSL } from "./shader-light.js";
import { MATERIALS_GLSL } from "./shader-materials.js";
export const VERTEX_SHADER = `#version 300 es
in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }
`;
export const MAX_LAYERS = 4;
export const FRAGMENT_SHADER = `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uSdf;
uniform vec2 uSdfOrigin;
uniform vec2 uSdfSize;
uniform vec2 uResolution;
uniform float uK;              // device px per mm
uniform int uLayerCount;
uniform int uLayerKind[${MAX_LAYERS}];
uniform vec3 uLayerColor[${MAX_LAYERS}];
uniform float uLayerOffset[${MAX_LAYERS}];
uniform vec4 uLayerShape[${MAX_LAYERS}];   // thicknessMm, rollMm, puff, edgeSoftMm
uniform vec4 uLayerShape2[${MAX_LAYERS}];  // fuzzMm, wobbleMm, wobbleWavelengthMm, unused
uniform float uLayerSheen[${MAX_LAYERS}];
uniform float uMaxOutsetMm;
uniform vec3 uBackdropColor;
uniform vec2 uToLight;
uniform int uMainLayer;        // index of the box's main material layer
uniform int uRectLayer;        // layer shaped by a rounded rectangle (a back plate), or -1
uniform int uReversed;         // 1: that rectangle is a slab with the letters cut out of it
uniform vec4 uRect;            // its centre and half size, device px
uniform float uRectRadius;
uniform int uWoodCut;          // 0 straight, 1 cathedral, 2 knotty
uniform vec2 uWoodOrigin;      // box centre, device px
uniform vec2 uViewOrigin;      // camera pan, device px: material textures stay put on the letters when panning
uniform float uWoodSeed;
uniform int uLightMode;        // 0 none, 1 LED flex, 2 glass neon, 3 backlight halo (light.ts)
uniform float uGlowMm;         // glow or halo falloff
uniform float uGlowReachMm;    // the glow has faded out this far past the letters
uniform float uTubeMm;         // glass neon tube diameter
uniform float uDepthMm;        // LED flex side wall depth
uniform float uStandoffMm;     // backlight: letters' distance from the wall
uniform float uViewDistMm;     // camera distance, for side walls and returns
uniform int uPlateInAxis;      // 1: LED flex's bridged acrylic plate is in the G channel (distance outside it)
uniform float uLightLevel;     // switch-on: 0 unlit, 1 full (light-animation.ts)
uniform vec3 uWarmUp;          // mercury warm-up: x where it starts, x where it ends (device px), progress 0..1
uniform int uClearTube;        // 1: clear glass neon (red, orange), see-through when off; 0: milky phosphor
uniform int uLightAdditive;    // 1: a lit pass writes premultiplied colour and its light adds to what is under it
out vec4 outColor;

${MATERIALS_GLSL}

float sdfAt(vec2 p) {
  vec2 uv = (p - uSdfOrigin) / uSdfSize;
  if (uLayerCount == 0 || uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) return -1e4;
  return texture(uSdf, uv).r;
}
// Signed distance (positive inside) to the plate rectangle.
float rectSigned(vec2 p) {
  vec2 q = abs(p - uRect.xy) - (uRect.zw - uRectRadius);
  return -(length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - uRectRadius);
}
// A studio backdrop: a soft pool of key light above the middle, falling off gently toward the edges and corners.
float measureBackdropGradient(vec2 p) {
  vec2 screen = (p / uResolution - vec2(0.45, 0.38)) * vec2(uResolution.x / uResolution.y, 1.0);
  float pool = exp(-dot(screen, screen) / 0.32);
  return 0.9 + 0.16 * pool - 0.04 * (p.y / uResolution.y);
}

${LIGHT_GLSL}

float layerSigned(int i, float sdf, vec2 m, bool detailed) {
  float s = i == uRectLayer ? rectSigned(m * uK + uViewOrigin) : sdf + uLayerOffset[i] * uK;
  if (i == uRectLayer && uReversed == 1) s = min(s, -sdf);  // the letters are holes in the slab
  if (detailed && abs(s) < 4.0 * uK) {
    float fuzz = uLayerShape2[i].x;
    float wander = min(0.22, fuzz * 2.0 + 0.03);
    s += wander * uK * smoothNoise(m / 16.0, 101 * i + 7) + fuzz * uK * valueNoise(m / 0.3, 101 * i + 8);
  }
  return s;
}
float layerCoverage(int i, float s) {
  float soft = max(0.6, uLayerShape[i].w * uK);
  float c = clamp(s / soft + 0.5, 0.0, 1.0);
  return c;
}
float heightAt(vec2 p, bool detailed) {
  float sdf = sdfAt(p);
  vec2 m = (p - uViewOrigin) / uK;
  float h = 0.6 * uK * smoothNoise(m / 70.0, 3);
  for (int i = 0; i < ${MAX_LAYERS}; i++) {
    if (i >= uLayerCount) break;
    float s = layerSigned(i, sdf, m, detailed);
    float c = layerCoverage(i, s);
    if (c <= 0.0) continue;
    vec4 sh = uLayerShape[i];
    int kind = uLayerKind[i];
    float roll = smoothstep(-0.5, sh.y * uK, s);
    float dome = smoothstep(0.0, sh.y * uK * 3.0, s);
    float plateau = sh.x * uK * (0.35 + 0.65 * roll) * (1.0 - sh.z + sh.z * dome);
    if (detailed) {
      if (kind == 5) plateau *= brickAt(m).height;
      if (kind == 6) plateau += uK * woodRelief(m);
      if (kind == 7) plateau += uK * (0.012 * metalGrooves(m) + 0.35 * smoothNoise(m / 60.0, 95));
    }
    float wob = detailed ? uLayerShape2[i].y * uK * smoothNoise(m / uLayerShape2[i].z, i + 40) : 0.0;
    h += c * (plateau + wob);
  }
  return h;
}

void main() {
  vec2 p = vec2(gl_FragCoord.x, uResolution.y - gl_FragCoord.y);
  vec2 m = (p - uViewOrigin) / uK;
  float sdf = sdfAt(p);
  // Light materials shade their own pass: glow on the wall, the strip or tube, the acrylic plate.
  if (uLayerCount > 0 && (uLightMode == 1 || uLightMode == 2)) { outColor = shadeLightPass(p, m); return; }
  float reach = sdf + uMaxOutsetMm * uK;
  if (uRectLayer >= 0) reach = max(reach, rectSigned(p));
  bool near = reach > -6.0 * uK;
  if (uLayerCount > 0 && !near) { outColor = uLightMode == 3 ? shadeBacklitSurroundings(p, m, 0.0) : vec4(0.0); return; }

  // Albedo: backdrop, then each layer over it.
  float backdropGradient = measureBackdropGradient(p);
  vec3 col = uBackdropColor * backdropPattern(m) * backdropGradient;
  float sheen = 0.0, metal = 0.0, mirror = 0.0, glass = 0.0, cover = 0.0, mainCover = 0.0;
  vec3 f0 = vec3(0.0), tint = vec3(1.0);
  if (near) {
    for (int i = 0; i < ${MAX_LAYERS}; i++) {
      if (i >= uLayerCount) break;
      float c = layerCoverage(i, layerSigned(i, sdf, m, true));
      if (c <= 0.0) continue;
      int kind = uLayerKind[i];
      vec3 a;
      if (kind == 5) a = brickAlbedo(m, uLayerColor[i]);
      else if (kind == 6) a = woodAlbedo(m, uLayerColor[i]);
      else if (kind == 9) a = uLayerColor[i];
      else a = uLayerColor[i] * 0.2;  // metal and mirror: their colour comes from reflections below
      col = mix(col, a, c);
      sheen = mix(sheen, uLayerSheen[i], c);
      metal = mix(metal, kind == 7 ? 1.0 : 0.0, c);
      mirror = mix(mirror, kind == 10 ? 1.0 : 0.0, c);
      glass = mix(glass, kind == 9 ? 1.0 : 0.0, c);
      if (kind == 7 || kind == 10) f0 = mix(f0, uLayerColor[i], c);
      if (kind == 9) tint = mix(tint, uLayerColor[i], c);
      cover = max(cover, c);
      if (i == uMainLayer) mainCover = c;
    }
  }

  // Relief from the height's slope.
  float h = heightAt(p, near);
  float dx = heightAt(p + vec2(1.0, 0.0), near) - h;
  float dy = heightAt(p + vec2(0.0, 1.0), near) - h;
  vec3 n = normalize(vec3(-dx, -dy, 1.0));
  float el = radians(38.0);
  vec3 L = vec3(uToLight * cos(el), sin(el));
  float lambert = max(0.0, dot(n, L)) / L.z;
  float light = 1.0 + 0.75 * (lambert - 1.0);
  vec3 H = normalize(L + vec3(0.0, 0.0, 1.0));
  float spec = sheen * pow(max(0.0, dot(n, H)), 40.0) * 0.9;

  // Cast shadow and ambient occlusion, from a cheap height (no fibre noise).
  float shade = 1.0;
  if (near) {
    float hc = heightAt(p, false);
    vec2 at = p + uToLight * 1.6 * uK;
    vec2 side = vec2(-uToLight.y, uToLight.x) * 0.8 * uK;
    float occ = heightAt(at, false) + heightAt(at + side, false) + heightAt(at - side, false);
    float castShadow = clamp((occ / 3.0 - hc - 0.08 * uK) / (0.9 * uK), 0.0, 1.0);
    float R = 2.2 * uK;
    float ao = heightAt(p + vec2(R, R) * 0.7071, false) + heightAt(p + vec2(-R, R) * 0.7071, false)
             + heightAt(p + vec2(R, -R) * 0.7071, false) + heightAt(p - vec2(R, R) * 0.7071, false);
    float occl = clamp((ao / 4.0 - hc) / (1.2 * uK), 0.0, 1.0);
    shade = (1.0 - 0.42 * castShadow) * (1.0 - 0.3 * occl);
  }
  // Around the letters a box pass only darkens what is under it (the backdrop or another box).
  if (uLayerCount > 0 && cover <= 0.002) {
    if (uLightMode == 3) { outColor = shadeBacklitSurroundings(p, m, 1.0 - shade); return; }
    // Brick: a soft, wide drop shadow from the piece's outline (offset away from the light, blurred over ~4.5 mm)
    // instead of the crisp height-traced one.
    if (uLayerKind[uMainLayer] == 5) {
      vec2 q = p + uToLight * 2.2 * uK;
      float inside = sdfAt(q) + uMaxOutsetMm * uK;
      if (uRectLayer >= 0) inside = max(inside, rectSigned(q));
      if (uReversed == 1) inside = min(rectSigned(q), -sdfAt(q));  // a slab: its holes are only shaded near their edges
      float soft = smoothstep(-4.5 * uK, 1.5 * uK, inside);  // stays inside the 6 mm the pass paints
      outColor = vec4(0.0, 0.0, 0.0, 0.3 * soft * soft);
      return;
    }
    outColor = vec4(0.0, 0.0, 0.0, 1.0 - shade);
    return;
  }

  vec2 rel = p / uResolution - 0.5;
  float falloff = 1.0 + 0.05 * dot(rel, uToLight) * 2.0;
  vec3 c = col * light * shade * falloff + spec * shade;

  // A camera above the middle of the screen, 1.4 screen heights away: the view direction varies across the surface.
  vec3 view = normalize(vec3((p - 0.5 * uResolution) / (1.4 * uResolution.y), -1.0));
  vec3 r = reflect(view, n);
  float facing = clamp(n.z, 0.0, 1.0);
  // Where this pixel sits in its box (about -0.5..0.5 across a line of text), bent by the surface normal: the window a
  // polished box reflects stays on that box wherever it is placed.
  vec2 roomQ = (p - uWoodOrigin) / (0.5 * uResolution.y) + 1.6 * n.xy;
  // Metal: a conductor reflecting the studio, tinted by its F0 (Schlick fresnel). Mirror: the same, polished.
  if (metal + mirror > 0.0) {
    vec3 fres = f0 + (1.0 - f0) * pow(1.0 - facing, 5.0);
    vec3 brushed = fres * reflectStudio(r, 0.22) * (0.35 + 0.65 * shade) * falloff;
    vec3 polished = fres * reflectRoom(r, roomQ, 0.0) * (0.5 + 0.5 * shade);
    c = mix(c, brushed, metal);
    c = mix(c, polished, mirror);
  }
  // Glass: what is under the box shows through (alpha), tinted; the bevels bend light away and read dark and saturated,
  // the face reflects the room (Schlick, F0 = 0.04) and catches a sharp highlight.
  float alpha = uLayerCount > 0 ? clamp(cover * 3.0, 0.0, 1.0) : 1.0;
  if (glass > 0.0) {
    float bevel = smoothstep(0.01, 0.25, 1.0 - facing);
    float fres = 0.04 + 0.96 * pow(1.0 - facing, 5.0);
    vec3 refl = reflectRoom(r, roomQ, 0.01);
    float glint = pow(max(0.0, dot(n, H)), 300.0) * 2.5;
    float lum = dot(tint, vec3(0.2126, 0.7152, 0.0722));
    // Light enters on the lit side and leaves concentrated through the far bevel: a glowing inner rim (a caustic).
    float rim = 4.0 * bevel * (1.0 - bevel);
    vec2 slope = n.xy / max(length(n.xy), 1e-4);
    float caustic = rim * max(0.0, dot(slope, -uToLight));
    vec3 body = tint * mix(0.95, 0.2, bevel) * (0.6 + 0.4 * shade) + tint * 2.2 * caustic;
    // How much of what is under the box passes: most of it through the face (less through dark tints), little through bevels.
    float see = mix(0.8, 0.3, bevel) * mix(0.5, 1.0, lum);
    vec3 glassColor = body * (1.0 - see) + refl * clamp(fres * 3.0 + 0.04, 0.0, 1.0) + glint;
    float glassAlpha = clamp(1.0 - see + dot(glassColor, vec3(0.333)) * 0.5, 0.0, 1.0);
    c = mix(c, glassColor / max(glassAlpha, 0.05), glass);
    alpha *= mix(1.0, glassAlpha, glass);
  }
  if (uLayerCount > 0 && uLightMode == 3) c = lightBacklitPieces(c, p, m, mainCover);
  float grain = (hash2(ivec2(p), 77) - 0.5) * 0.025;
  c = pow(clamp(c + grain, 0.0, 1.0), vec3(1.0 / 1.05));
  outColor = vec4(c, alpha);
  if (uLightAdditive == 1) outColor.rgb *= alpha;
}
`;
