// GLSL for light: LED neon flex, glass neon (a tube along the stroke centre line) and the backlight halo behind solid
// letters. Ported from the neon mockup (neon-mockup.html). Light is computed in linear units over the backdrop and
// written back as (colour, alpha) for the app's SRC_ALPHA blend, so the result over the backdrop is exact.
// Needs: sdfAt, rectSigned (shader.ts), the noise and wood helpers (shader-materials.ts), measureBackdropGradient.
import { GLASS_NEON_RULES } from "../light.js";
import { LED_WIRES_GLSL } from "./shader-led-wires.js"; // LED wires
/** A number as a GLSL float literal. */
function formatGlslFloat(v) {
    return Number.isInteger(v) ? `${v}.0` : `${v}`;
}
const N = Object.fromEntries(Object.entries(GLASS_NEON_RULES).map(([k, v]) => [k, formatGlslFloat(v)]));
export const LIGHT_GLSL = /* glsl */ `
// ---------- light: the wall the light falls on ----------
vec3 gB;            // backdrop under the pixel, display
vec3 gBlin;         // the same, linear
vec3 gWallAlbedo;   // how the backdrop reflects added light, linear
float gDay;         // 0 dark backdrop (the room is dark), 1 light backdrop (daylight)
vec3 gEmit;         // light colour, linear, max channel 1
float gIntensity;
float gSolid;       // coverage of opaque parts (strip, tube): the least alpha of the pass
float gLevel;       // switch-on level under the pixel: 0 unlit, 1 full (light-animation.ts)

const vec3 HALO_WARM_WHITE = vec3(1.0, 0.68, 0.36);

vec3 mapTone(vec3 x) { return 1.0 - exp(-x); }
float measureLuminance(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
vec3 convertToLinear(vec3 c) { return pow(max(c, 0.0), vec3(2.2)); }
vec3 convertToDisplay(vec3 c) { return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2)); }
float measureMaxChannel(vec3 c) { return max(c.r, max(c.g, c.b)); }

/** The backdrop pass's colour under p (without its faint relief and grain), and how it takes light. */
void describeLightWall(vec2 p, vec2 m) {
  vec2 rel = p / uResolution - 0.5;
  float falloff = 1.0 + 0.05 * dot(rel, uToLight) * 2.0;
  gB = pow(clamp(uBackdropColor * backdropPattern(m) * measureBackdropGradient(p) * falloff, 0.0, 1.0), vec3(1.0 / 1.05));
  gBlin = convertToLinear(gB);
  vec3 base = convertToLinear(uBackdropColor);
  gWallAlbedo = 0.7 * base / max(measureMaxChannel(base), 1e-3);
  gDay = smoothstep(0.3, 0.7, measureLuminance(uBackdropColor));
}

// ---------- switch-on (light-animation.ts, research rules 9 and 11) ----------
// Mercury tubes warm up from dim and uneven to full, one end first: the front sweeps across the box.
float measureSwitchOnLevel(vec2 m, vec2 p) {
  if (uWarmUp.z >= 1.0) return uLightLevel;
  float span = uWarmUp.y - uWarmUp.x;
  float t = abs(span) > 1.0 ? clamp((p.x - uWarmUp.x) / span, 0.0, 1.0) : 0.0;
  float local = clamp(1.8 * uWarmUp.z - 0.8 * t, 0.0, 1.0);
  float uneven = 1.0 + 0.4 * (1.0 - local) * smoothNoise(m / 22.0, 61);
  return uLightLevel * mix(0.05, 1.0, local * local) * uneven;
}

// ---------- SDF helpers ----------
float axisAt(vec2 p) {  // distance to the letters' centre line, device px
  vec2 uv = (p - uSdfOrigin) / uSdfSize;
  if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) return 1e4;
  return texture(uSdf, uv).g;
}
vec2 sdfGradientAt(vec2 p) {
  vec2 g = vec2(sdfAt(p + vec2(1.0, 0.0)) - sdfAt(p - vec2(1.0, 0.0)), sdfAt(p + vec2(0.0, 1.0)) - sdfAt(p - vec2(0.0, 1.0)));
  float l = length(g);
  return l > 1e-4 ? g / l : vec2(0.0, -1.0);
}
// Local stroke half width (device px): the SDF on the ridge reached by walking up the gradient (binary search).
float estimateStrokeHalfWidth(vec2 p, float s, float maxHalfPx) {
  vec2 g = sdfGradientAt(p);
  float lo = 0.0, hi = maxHalfPx + max(-s, 0.0);
  for (int i = 0; i < 9; i++) {
    float t = 0.5 * (lo + hi);
    if (sdfAt(p + g * t) >= s + t - 0.9) lo = t; else hi = t;
  }
  return max(s + lo - 0.9, sdfAt(p + g * 0.5 * (lo + hi)));
}
// How much glyph surrounds p within ~rMm (0..1): two rings of 8 soft samples. Lights closed counters more than open wall.
float gatherEmitterDensity(vec2 p, float rMm) {
  float acc = 0.0;
  float jitter = fract(52.9829189 * fract(dot(floor(p), vec2(0.06711056, 0.00583715))));
  for (int j = 0; j < 2; j++) {
    float R = rMm * uK * (j == 0 ? 0.6 : 1.4);
    float w = j == 0 ? 0.6 : 0.4;
    for (int i = 0; i < 8; i++) {
      float a = (float(i) + 0.5 * float(j) + jitter) * PI / 4.0;
      float s = sdfAt(p + R * vec2(cos(a), sin(a)));
      acc += w * clamp(0.5 + s / (0.8 * R), 0.0, 1.0);
    }
  }
  return acc / 8.0;
}
// The glow fades to nothing at the reach the box pass paints, so it never clips at the pass bounds.
float fadeGlowAtReach(float dMm) {
  float t = 1.0 - smoothstep(0.25 * uGlowReachMm, uGlowReachMm, dMm);
  return t * t;
}

// ---------- composition ----------
float stuccoHeight(vec2 m) { return 0.06 * valueNoise(m / 1.6, 13) + 0.02 * valueNoise(m / 0.6, 14) + 0.25 * smoothNoise(m / 8.0, 15); }
// Grazing light from the sign (arriving along toLight, in the wall plane) brightens bump sides facing it.
float shadeStuccoRelief(vec2 m, vec2 toLight, float strength) {
  float e = 0.3, h = stuccoHeight(m);
  vec2 slope = vec2(stuccoHeight(m + vec2(e, 0.0)) - h, stuccoHeight(m + vec2(0.0, e)) - h) / e;
  return clamp(1.0 + strength * dot(slope, toLight), 0.4, 1.6);
}
// Light G falling on the wall, premultiplied over the backdrop (linear): mix(B, C, a) equals the lit wall exactly.
vec4 composeAddedLightOverBackdrop(vec3 G) {
  vec3 B = gBlin;
  vec3 target = 1.0 - (1.0 - B) * exp(-gWallAlbedo * G);
  vec3 ac = clamp((target - B) / max(1.0 - B, 1e-3), 0.0, 1.0);
  float a = measureMaxChannel(ac);
  if (a < 1e-4) return vec4(0.0);
  return vec4(clamp(B + (target - B) / a, 0.0, 1.0) * a, a);
}
// Light bounced off the wall saturates with distance: near the source it keeps its hue, far away it is the hue squared.
vec3 computeWallGlowColor(vec3 c, float dMm) { return mix(pow(c, vec3(1.8)), pow(c, vec3(1.1)), exp(-dMm / (0.6 * uGlowMm))); }
vec4 overPremul(vec4 acc, vec3 c, float a) { return vec4(c * a + acc.rgb * (1.0 - a), a + acc.a * (1.0 - a)); }
// Where a layer depthMm above the wall lands on screen, relative to its base: a camera above the screen centre.
vec2 computePerspectiveOffset(vec2 p, float depthMm) { return (0.5 * uResolution - p) * depthMm / uViewDistMm; }
// Writes the target (premultiplied linear over the backdrop) for the pass's blend.
// Additive (on screen, premultiplied ONE / ONE_MINUS_SRC_ALPHA): alpha only where it darkens or is opaque, the rest
// adds, so over the backdrop the result is exactly T and over another glow the two sum.
// Straight (transparent export, SRC_ALPHA): the least alpha whose blend over the backdrop gives T, at least the
// opaque parts' coverage.
vec4 encodeLightOverBackdrop(vec4 acc, vec2 p) {
  vec3 T = convertToDisplay(acc.rgb + gBlin * (1.0 - acc.a));
  vec3 B = gB;
  if (measureMaxChannel(abs(T - B)) > 2.0 / 255.0) T += (hash2(ivec2(p), 7) - 0.5) / 255.0;
  if (uLightAdditive == 1) {
    float a = clamp(max(measureMaxChannel((B - T) / max(B, 1e-3)), gSolid), 0.0, 1.0);
    return vec4(max(T - B * (1.0 - a), 0.0), a);
  }
  vec3 need = max((T - B) / max(1.0 - B, 1e-3), (B - T) / max(B, 1e-3));
  float a = clamp(max(measureMaxChannel(need), gSolid), 0.0, 1.0);
  if (a < 1.0 / 512.0) return vec4(0.0);
  return vec4(clamp(B + (T - B) / a, 0.0, 1.0), a);
}

// ---------- clear acrylic back plate (layer 0 under a light material) ----------
// LED flex's cut-out plate comes bridged between letters from the CPU (G channel, distance outside it).
float measurePlateSigned(vec2 p) {
  if (uRectLayer == 0) return rectSigned(p);
  if (uPlateInAxis == 1) return -axisAt(p);
  return sdfAt(p) + uLayerOffset[0] * uK;
}
// Layered cut edges (front, refracted back edge, chamfer) lit by the glow, a Fresnel sheen, dust and fine scratches.
vec4 shadeAcrylicPlate(vec4 acc, vec2 p, vec2 m, vec3 G) {
  if (uMainLayer == 0) return acc;
  float ps = measurePlateSigned(p);
  vec2 back = computePerspectiveOffset(p, 5.0) + vec2(0.0, 0.5 * uK);
  float ps2 = measurePlateSigned(p + back);
  float inside = clamp(ps + 0.5, 0.0, 1.0);
  float glowLum = measureLuminance(G);
  vec3 tint = convertToLinear(uLayerColor[0]);
  tint /= max(measureMaxChannel(tint), 1e-3);
  // Daylight: the plate's soft shadow on the wall.
  float sh = smoothstep(-3.0 * uK, 0.5 * uK, measurePlateSigned(p - vec2(0.8, 2.0) * uK)) * (1.0 - inside);
  acc = overPremul(acc, vec3(0.0), 0.12 * sh * gDay);
  // Fresnel: the face reflects the room more toward the edges of the view.
  vec2 off = (p - 0.5 * uResolution) / uViewDistMm / uK;
  float fres = 0.04 + 0.5 * pow(clamp(length(off) * 1.6, 0.0, 1.0), 5.0);
  acc = overPremul(acc, vec3(1.0), inside * fres * mix(0.08, 1.0, gDay));
  vec3 edgeLight = mapTone(G * 1.8 + vec3(mix(0.05, 1.2, gDay))) * tint;
  float edgeA = clamp(0.35 + 1.0 * glowLum, 0.0, 0.95);
  acc = overPremul(acc, edgeLight, edgeA * exp(-pow(ps / (0.28 * uK), 2.0)));
  acc = overPremul(acc, edgeLight, 0.55 * edgeA * exp(-pow(ps2 / (0.3 * uK), 2.0)));
  acc = overPremul(acc, edgeLight, 0.3 * edgeA * exp(-pow((ps - 1.4 * uK) / (0.35 * uK), 2.0)));  // chamfer seen through the face
  acc = overPremul(acc, vec3(0.25), 0.25 * gDay * exp(-pow((ps - 0.45 * uK) / (0.2 * uK), 2.0)));
  vec2 cell = floor(m / 0.8);
  vec2 f = fract(m / 0.8) - 0.5 - 0.3 * (vec2(hash2(ivec2(cell), 21), hash2(ivec2(cell), 22)) - 0.5);
  float dust = step(0.97, hash2(ivec2(cell), 23)) * (1.0 - smoothstep(0.03, 0.09, length(f)));
  vec2 sg = m / 25.0, sc = floor(sg);
  float a = 6.28 * hash2(ivec2(sc), 24);
  vec2 dir = vec2(cos(a), sin(a)), d = (fract(sg) - 0.5) * 25.0;
  float scratch = step(0.6, hash2(ivec2(sc), 25)) * (1.0 - smoothstep(0.02, 0.06, abs(dot(d, vec2(-dir.y, dir.x))))) * step(abs(dot(d, dir)), 7.0);
  float scatter = clamp(0.15 + 1.2 * glowLum, 0.0, 1.0) * mix(1.0, 0.6, gDay);
  acc = overPremul(acc, mapTone(G * 2.0 + vec3(0.6)), inside * scatter * (0.5 * dust + 0.18 * scratch));
  return acc;
}

${LED_WIRES_GLSL}
// ---------- LED neon flex: a frosted silicone strip whose face is the filled glyph ----------
vec4 shadeLedNeonFlex(vec2 p, vec2 m) {
  float s = sdfAt(p);
  // Side wall: the face swept back to the backer, toward the view centre, plus a small camera tilt.
  vec2 v = computePerspectiveOffset(p, uDepthMm) + vec2(-0.12, 0.06) * uDepthMm * uK;
  float wallS = -1e4, wallT = 0.0;
  for (int i = 1; i <= 4; i++) {
    float w = sdfAt(p - v * float(i) / 4.0);
    if (w > wallS) { wallS = w; wallT = float(i) / 4.0; }
  }
  float base = max(s, wallS);
  // Halo on the wall: a hot band, a wide spill weighted by how much strip is near, a far fill, a pool lower down.
  vec3 G = vec3(0.0);
  if (base < 1.0) {
    float d = max(-base, 0.0) / uK;
    float density = gatherEmitterDensity(p, uGlowMm);
    float dUp = max(-sdfAt(p - vec2(0.0, 0.5 * uGlowMm * uK)), 0.0) / uK;
    float I = 3.5 * exp(-d / (0.25 * uGlowMm)) + (0.6 + 5.5 * density) * exp(-d / (1.3 * uGlowMm))
            + 0.45 * exp(-d / (4.0 * uGlowMm)) + 0.6 * exp(-dUp / (0.7 * uGlowMm));
    float relief = shadeStuccoRelief(m, sdfGradientAt(p), 0.9 * exp(-d / (1.5 * uGlowMm)));
    G = computeWallGlowColor(gEmit, d) * gIntensity * I * relief * fadeGlowAtReach(d);
  }
  vec4 acc = composeAddedLightOverBackdrop(G);
  acc = shadeLedWires(acc, p, m, G);  // LED wires (led-wires.ts), behind the acrylic
  acc = shadeAcrylicPlate(acc, p, m, G);
  // Daylight: the strip's soft shadow on the backer.
  float sh = sdfAt(p - vec2(1.2, 3.5) * uK);
  acc = overPremul(acc, vec3(0.0), 0.28 * gDay * smoothstep(-3.0 * uK, 1.0 * uK, sh) * clamp(-s, 0.0, 1.0));
  // Side wall: diffuse silicone, deeper and darker toward the backer.
  if (wallS > -1.0) {
    vec3 E = gEmit * gIntensity * mix(1.7, 0.8, wallT) * (1.0 + 0.04 * valueNoise(m * 3.0, 35)) + vec3(0.25 * gDay);
    if (gLevel < 1.0) E += mix(vec3(1.0), gEmit, 0.15) * mix(0.04, 0.7, gDay) * mix(1.0, 0.6, wallT) * (1.0 - gLevel);
    float a = clamp(wallS + 0.5, 0.0, 1.0) * clamp(0.5 - s, 0.0, 1.0);
    acc = overPremul(acc, mapTone(E), a);
    gSolid = max(gSolid, a);
  }
  // Face: hot centre, saturating to deep colour at the sides and the rounded ends.
  if (s > -1.0) {
    float H = estimateStrokeHalfWidth(p, max(s, 0.0), 20.0 * uK);
    float u = clamp(s / max(H, 1.0), 0.0, 1.0);
    float prof = smoothstep(0.05, 0.85, u);
    float roll = smoothstep(0.0, 0.9 * uK, s);
    float grain = 0.045 * valueNoise(m * 2.5, 31) + 0.03 * valueNoise(m * 7.0, 34) + 0.03 * (hash2(ivec2(floor(m / 0.12)), 32) - 0.5);
    float swell = 0.06 * smoothNoise(m / 12.0, 33);
    float I = gIntensity * mix(2.2, 3.3, prof) * (0.75 + 0.25 * roll) * (1.0 + grain + swell * prof);
    // Light piped through the silicone wall exits at the moulded arris, ~1 mm inside the edge.
    I *= 1.0 + 0.6 * exp(-pow((s / uK - 0.9) / 0.6, 2.0));
    vec3 E = gEmit * I + vec3(1.0, 0.92, 0.85) * 0.025 * I * prof * prof;
    vec2 g = sdfGradientAt(p);
    vec3 n = normalize(vec3(-g * (1.0 - roll) * 0.8, 1.0));
    vec3 Lr = normalize(vec3(uToLight * 0.8, 0.6));
    float sheen = pow(max(dot(n, normalize(Lr + vec3(0.0, 0.0, 1.0))), 0.0), 10.0);
    E += vec3(mix(0.03, 0.35, gDay)) * sheen;
    // Switched off: milky silicone with a faint tint.
    if (gLevel < 1.0) E += mix(vec3(1.0), gEmit, 0.15) * mix(0.08, 1.2, gDay) * (0.85 + 0.15 * prof) * (1.0 - gLevel);
    float a = clamp(s + 0.5, 0.0, 1.0);
    acc = overPremul(acc, mapTone(E), a);
    gSolid = max(gSolid, a);
  }
  return acc;
}

// ---------- glass neon: a thin round tube along the centre line, near-white core, saturated body, wide glow ----------
// Fixtures (neon-fixtures.ts), device px: B the electrode field (distance along the tube from a free end), A the
// distance to the nearest support clip. Rules in tube diameters D (light.ts GLASS_NEON_RULES).
vec2 readNeonFixtures(vec2 p) {
  vec2 uv = (p - uSdfOrigin) / uSdfSize;
  if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) return vec2(1e4);
  return texture(uSdf, uv).ba;
}
float measureSegmentDistance(vec2 p, vec2 a, vec2 b) {
  vec2 ab = b - a;
  float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
  return length(p - a - ab * t);
}
// Where the support clip nearest p sits (device px), from the clip distance's gradient.
vec2 locateNearestClip(vec2 p, float clipPx) {
  vec2 g = vec2(readNeonFixtures(p + vec2(1.0, 0.0)).y - readNeonFixtures(p - vec2(1.0, 0.0)).y,
                readNeonFixtures(p + vec2(0.0, 1.0)).y - readNeonFixtures(p - vec2(0.0, 1.0)).y);
  float l = length(g);
  return l > 1e-4 ? p - g / l * clipPx : p;
}
vec4 shadeGlassNeon(vec2 p, vec2 m) {
  float D = uTubeMm, r = 0.5 * D;
  vec2 g = sdfGradientAt(p);
  // Distance to the glyph's skeleton (the texture's G channel): continuous across junctions, ends and gaps.
  float dT = axisAt(p) / uK * ${N.axisFieldScale};
  vec2 ga = vec2(axisAt(p + vec2(1.0, 0.0)) - axisAt(p - vec2(1.0, 0.0)), axisAt(p + vec2(0.0, 1.0)) - axisAt(p - vec2(0.0, 1.0)));
  vec2 fixtures = readNeonFixtures(p);
  float along = fixtures.x / uK, clipMm = fixtures.y / uK;
  // Free ends: the light fades out, then a short blackened stretch narrows as the tube bends back into the backer.
  float lit = sqrt(smoothstep(${N.electrodeD} * D, (${N.electrodeD} + ${N.fadeD}) * D, along));
  float electrode = 1.0 - smoothstep((${N.electrodeD} - 0.1) * D, (${N.electrodeD} + 0.05) * D, along);
  float rr = r * mix(${N.electrodeWidth}, 1.0, smoothstep(-0.2 * D, 0.4 * D, along));
  float side = clamp(dT / (0.3 * r), 0.0, 1.0) * clamp(2.0 * dot(ga, uToLight), -1.0, 1.0);
  float dd = max(dT - rr, 0.0);
  // The dark ends dim the tube's own bloom; farther out the glow comes from the whole sign.
  float bloomLit = mix(lit, 1.0, smoothstep(0.5 * D, ${N.glowDimD} * D, dd));
  float spillLit = mix(mix(0.6, 1.0, lit), 1.0, smoothstep(0.5 * D, ${N.glowDimD} * D, dd));
  // Glow: tight colour bloom, a dip where the tube's glass wall meets the backer, then the wide spill.
  float dip = 1.0 - 0.75 * exp(-pow((dd - 0.35 * r) / (0.25 * r), 2.0));
  float relief = shadeStuccoRelief(m, g, 1.2 * exp(-dd / (1.5 * uGlowMm)));
  vec3 G = gIntensity * (gEmit * dip * 3.0 * exp(-dd / (0.6 * r)) * bloomLit + computeWallGlowColor(gEmit, dd) * 1.8 * exp(-dd / uGlowMm) * relief * spillLit);
  G *= fadeGlowAtReach(dd);
  vec4 acc = composeAddedLightOverBackdrop(G);
  acc = shadeAcrylicPlate(acc, p, m, G);
  // Mounting: the tube floats on posts; room light casts its soft shadow (and the posts') on the backer.
  float offMm = ${N.standoffD} * D * ${N.shadowSlope};
  float pen = 0.3 * r + 0.3 * offMm;
  float dS = axisAt(p + uToLight * offMm * uK) / uK * ${N.axisFieldScale};
  float shadow = 1.0 - smoothstep(r - 0.5 * pen, r + pen, dS);
  bool nearClip = clipMm < (${N.standoffD} * ${N.shadowSlope} + ${N.clipWidthD} + 1.0) * D;
  vec2 clipAt = nearClip ? locateNearestClip(p, fixtures.y) : p;
  if (nearClip) {
    float dPost = measureSegmentDistance(p, clipAt, clipAt - uToLight * offMm * uK) / uK;
    shadow = max(shadow, 0.8 * (1.0 - smoothstep(0.1 * D, 0.1 * D + 0.5 * pen, dPost)));
  }
  acc = overPremul(acc, vec3(0.0), mix(0.04, 0.3, gDay) * shadow);
  // Contact shadow where the dark end enters the backer.
  float contact = (1.0 - smoothstep(0.0, 0.5 * D, along)) * exp(-pow(max(dT - 0.6 * r, 0.0) / (0.5 * r), 2.0));
  acc = overPremul(acc, vec3(0.0), mix(0.35, 0.45, gDay) * contact);
  if (nearClip) {
    // The post itself, behind the tube: it shows where perspective shifts its foot off the tube.
    vec2 foot = clipAt + computePerspectiveOffset(clipAt, ${N.standoffD} * D);
    float postCover = clamp((0.1 * D - measureSegmentDistance(p, clipAt, foot) / uK) * uK + 0.5, 0.0, 1.0);
    vec3 postE = vec3(mix(0.03, 0.35, gDay)) + gEmit * gIntensity * 0.6;
    acc = overPremul(acc, mapTone(postE), postCover);
    gSolid = max(gSolid, postCover);
  }
  float x = dT / rr;
  float cover = clamp((rr - dT) * uK + 0.5, 0.0, 1.0);
  if (cover > 0.0) {
    float body = sqrt(max(0.0, 1.0 - x * x));
    float core = exp(-pow(x / 0.4, 2.0));
    vec3 E = gEmit * gIntensity * (1.2 + 2.2 * body + 9.0 * core) + vec3(1.0) * gIntensity * 2.5 * core * core;
    // Glass wall: darker just inside it, a thin bright rim where it is seen edge-on.
    E *= mix(1.0, 0.7, smoothstep(0.7, 0.88, x)) * (1.0 + 0.9 * exp(-pow((x - 0.94) / 0.04, 2.0)));
    // Room light: a sharp specular line on the side facing the light, a faint one opposite (refraction).
    float xs = x * side;
    float spec = exp(-pow((xs - 0.55) / 0.08, 2.0)) + 0.3 * exp(-pow((xs + 0.75) / 0.06, 2.0));
    // Toward the electrode the light fades and the unlit phosphor tube shows.
    E = E * lit + vec3(mix(0.03, 0.5, gDay)) * (0.5 + 0.5 * body) * (1.0 - lit);
    // Switched off: a milky phosphor tube with a faint tint of its colour, or clear glass for neon red and orange.
    float off = 1.0 - clamp(gLevel, 0.0, 1.0);
    float rimSeen = smoothstep(0.5, 0.95, x);
    if (off > 0.0) {
      vec3 unlitE = uClearTube == 1 ? mix(vec3(1.0), gEmit, 0.45) * mix(0.05, 0.8, gDay) * (0.3 + 0.7 * rimSeen)
                                    : mix(vec3(1.0), gEmit, 0.12) * mix(0.07, 1.3, gDay) * (0.55 + 0.45 * body);
      E += unlitE * off * lit;
    }
    E += vec3(mix(0.12, 0.9, gDay)) * spec;
    // The blackened end: dark glass with a faint rim and highlight, darker where it turns into the backer.
    vec3 glassE = vec3(mix(0.012, 0.06, gDay)) * (0.6 + 0.4 * body) + gEmit * gIntensity * 0.04;
    glassE += vec3(mix(0.12, 0.5, gDay)) * spec * 0.5 + vec3(mix(0.03, 0.15, gDay)) * exp(-pow((x - 0.94) / 0.05, 2.0));
    glassE *= mix(0.3, 1.0, smoothstep(0.0, 0.3 * D, along));
    E = mix(E, glassE, electrode);
    // Clear glass, unlit: the backer shows through the tube, except at its walls and the blackened ends.
    float tubeCover = uClearTube == 1 && off > 0.0 ? cover * mix(1.0, mix(0.2 + 0.7 * rimSeen, 1.0, electrode), off) : cover;
    acc = overPremul(acc, mapTone(E), tubeCover);
    gSolid = max(gSolid, tubeCover);
  }
  // Support clips: a metal band around the tube, centred on the axis.
  if (nearClip) {
    // Distance along the tube from the clip: across the tube's tangent (from the axis gradient), or plain distance
    // on the ridge where that gradient vanishes.
    vec2 fromClip = (p - clipAt) / uK;
    float gl = length(ga);
    vec2 tangent = gl > 1e-4 ? vec2(-ga.y, ga.x) / gl : vec2(0.0);
    float qt = mix(length(fromClip), abs(dot(fromClip, tangent)), smoothstep(0.3, 0.8, gl));
    float band = clamp((0.5 * ${N.clipWidthD} * D - qt) * uK + 0.5, 0.0, 1.0);
    // Only this clip's own tube: neighbouring strokes within reach stay clear.
    float own = clamp((0.7 * D - length(fromClip)) * uK + 0.5, 0.0, 1.0);
    float clipCover = band * own * clamp((1.02 * r - dT) * uK + 0.5, 0.0, 1.0);
    if (clipCover > 0.0) {
      float cx = clamp(dT / (1.02 * r), 0.0, 1.0);
      float round = sqrt(max(0.0, 1.0 - cx * cx));
      float hi = exp(-pow((cx * side - 0.45) / 0.18, 2.0));
      // A thin wire: lit by the tube in the dark (hard to see), a grey metal line in daylight.
      vec3 clipE = vec3(mix(0.03, 0.35, gDay)) * (0.5 + 0.5 * round) + gEmit * gIntensity * mix(1.4, 0.3, gDay) * (1.0 - cx) + vec3(mix(0.2, 0.8, gDay)) * hi * 0.5;
      clipCover *= mix(0.55, 0.9, gDay);
      acc = overPremul(acc, mapTone(clipE), clipCover);
      gSolid = max(gSolid, clipCover);
    }
  }
  return acc;
}

/** A box pass of a light material (uLightMode 1 LED flex, 2 glass neon). */
vec4 shadeLightPass(vec2 p, vec2 m) {
  describeLightWall(p, m);
  vec3 c = convertToLinear(uLayerColor[uMainLayer]);
  gEmit = c / max(measureMaxChannel(c), 1e-3);
  // Whites are dimmer (the mockup's white panels), daylight a little brighter.
  float whiteness = min(gEmit.r, min(gEmit.g, gEmit.b));
  gIntensity = (uLightMode == 2 ? 0.9 : 1.0) * mix(1.0, 0.55, whiteness) * mix(1.0, 1.2, gDay);
  gSolid = 0.0;
  gLevel = uLightMode == 2 ? measureSwitchOnLevel(m, p) : uLightLevel;
  gIntensity *= gLevel;
  vec4 acc = uLightMode == 1 ? shadeLedNeonFlex(p, m) : shadeGlassNeon(p, m);
  return encodeLightOverBackdrop(acc, p);
}

// ---------- backlight: LEDs behind solid letters wash the wall with a warm-white halo ----------
float measureHaloIntensity() { return 1.4 * mix(1.0, 1.15, gDay) * uLightLevel; }
// The halo's footprint: the letters' outline on the wall, shifted by the stand-off's perspective.
vec2 computeBacklitFootprintShift(vec2 p) {
  return computePerspectiveOffset(p, uStandoffMm) + vec2(0.02, 0.05) * uStandoffMm * uK;
}
// Brightest at the footprint's edge, filling closed counters, falling off over uGlowMm.
vec3 computeBacklitHalo(vec2 p, vec2 m) {
  vec2 shift = computeBacklitFootprintShift(p);
  float sh = sdfAt(p - shift);
  float d = max(-sh, 0.0) / uK;
  float density = gatherEmitterDensity(p - shift, 0.6 * uGlowMm);
  float edge = 1.6 * exp(-d / (0.18 * uGlowMm));
  float spill = (0.55 + 2.6 * density) * exp(-d / uGlowMm);
  float relief = shadeStuccoRelief(m, sdfGradientAt(p - shift), 1.3 * exp(-d / uGlowMm));
  return mix(pow(HALO_WARM_WHITE, vec3(1.6)), HALO_WARM_WHITE, exp(-d / (0.5 * uGlowMm))) * measureHaloIntensity() * (edge + spill) * relief
       * smoothstep(-0.5 * uK, 0.6 * uK, -sh + 0.6 * uK) * fadeGlowAtReach(d + 0.45 * uStandoffMm);
}
// The letters' own colour for their sides (linear): metal and mirror F0, wood grain, glass tint.
vec3 measureBacklitReturnAlbedo(vec2 m) {
  int kind = uLayerKind[uMainLayer];
  vec3 col = uLayerColor[uMainLayer];
  if (kind == 6) return convertToLinear(woodAlbedo(m, col));
  if (kind == 9) return convertToLinear(col) * 0.35;
  return col * 0.55;
}
// The return: the letters' sides swept back toward the wall, lit by the halo, brightest at the wall end. Premultiplied linear.
vec4 traceBacklitReturn(vec2 p, vec2 m) {
  float s = sdfAt(p);
  vec2 back = 0.6 * computeBacklitFootprintShift(p);
  float ret = -1e4, retT = 0.0;
  for (int i = 1; i <= 6; i++) {
    float w = sdfAt(p - back * float(i) / 6.0);
    if (w > ret) { ret = w; retT = float(i) / 6.0; }
  }
  if (ret <= -1.0) return vec4(0.0);
  vec3 albedo = measureBacklitReturnAlbedo(m);
  float env = mix(0.045, 1.0, gDay);
  vec3 spillOnReturn = HALO_WARM_WHITE * measureHaloIntensity() * (0.05 + 0.35 * retT * retT);
  vec3 c = mapTone(albedo * (env * 0.45 + spillOnReturn));
  c += mapTone(HALO_WARM_WHITE * measureHaloIntensity() * albedo) * 0.5 * exp(-pow(ret / (0.25 * uK), 2.0)) * retT;
  float a = clamp(ret + 0.5, 0.0, 1.0) * clamp(0.5 - s, 0.0, 1.0);
  return vec4(c * a, a);
}
// ---------- backlight on a reversed box: a light box, a diffuser glowing through the letter holes ----------
// Depth from the slab's face to the diffuser behind it, mm.
float measureLightBoxDepthMm() { return 2.5 * uLayerShape[uMainLayer].x + 3.0; }
// The halo around the slab's outer edge: its rectangle on the wall, shifted by the stand-off's perspective.
vec3 computeLightBoxHalo(vec2 p, vec2 m) {
  vec2 q = p - computeBacklitFootprintShift(p);
  float sh = rectSigned(q);
  float d = max(-sh, 0.0) / uK;
  vec2 gr = vec2(rectSigned(q + vec2(1.0, 0.0)) - rectSigned(q - vec2(1.0, 0.0)), rectSigned(q + vec2(0.0, 1.0)) - rectSigned(q - vec2(0.0, 1.0)));
  float relief = shadeStuccoRelief(m, gr / max(length(gr), 1e-4), 1.3 * exp(-d / uGlowMm));
  float I = 1.3 * exp(-d / (0.22 * uGlowMm)) + 0.9 * exp(-d / uGlowMm);
  return mix(pow(HALO_WARM_WHITE, vec3(1.6)), HALO_WARM_WHITE, exp(-d / (0.5 * uGlowMm))) * measureHaloIntensity() * I * relief
       * smoothstep(-0.5 * uK, 0.6 * uK, -sh + 0.6 * uK) * fadeGlowAtReach(d + 0.45 * uStandoffMm);
}
// Inside a letter hole: the hole's wall (the slab's inner return) or the lit diffuser behind it. Premultiplied linear.
vec4 shadeLightBoxHole(vec2 p, vec2 m) {
  float s = sdfAt(p);
  if (s <= -0.5) return vec4(0.0);
  float depth = measureLightBoxDepthMm();
  vec2 back = computePerspectiveOffset(p, depth) + vec2(0.05, 0.12) * depth * uK;
  // The first depth (0 face .. 1 diffuser) where the line of sight meets the hole's wall.
  float wallT = 2.0;
  for (int i = 1; i <= 6; i++) {
    float t = float(i) / 6.0;
    if (wallT > 1.5 && sdfAt(p - back * t) < 0.0) wallT = t;
  }
  float I = measureHaloIntensity();
  float env = mix(0.045, 1.0, gDay);
  vec3 E;
  if (wallT < 1.5) {
    vec3 albedo = measureBacklitReturnAlbedo(m);
    E = mapTone(albedo * (env * 0.35 + HALO_WARM_WHITE * I * (0.15 + 1.4 * wallT * wallT)));
  } else {
    // Frosted diffuser: brightest mid-stroke, falling off toward the hole's edges.
    float sb = max(sdfAt(p - back), 0.0) / uK;
    float prof = mix(0.45, 1.0, 1.0 - exp(-sb / 1.6));
    E = mapTone(HALO_WARM_WHITE * I * 2.2 * prof + vec3(0.35 * prof * prof) * uLightLevel + vec3(0.25 * gDay));
  }
  float a = clamp(s + 0.5, 0.0, 1.0);
  return vec4(E * a, a);
}
// The lit wall (or the box under it) behind the slab's face at p: a hole's light inside the slab, the halo outside.
vec3 composeLightBoxUnderFace(vec2 p, vec2 m) {
  vec4 under = rectSigned(p) > 0.0 ? shadeLightBoxHole(p, m) : composeAddedLightOverBackdrop(computeLightBoxHalo(p, m));
  return under.rgb + gBlin * (1.0 - under.a);
}
/** Backlight, around a reversed box's slab and in its holes: the light box's diffuser and walls, the halo on the wall. */
vec4 shadeLightBoxSurroundings(vec2 p, vec2 m, float shadowAlpha) {
  describeLightWall(p, m);
  if (rectSigned(p) > 0.0) {
    vec4 hole = shadeLightBoxHole(p, m);
    gSolid = hole.a;
    return encodeLightOverBackdrop(hole, p);
  }
  vec4 acc = composeAddedLightOverBackdrop(computeLightBoxHalo(p, m));
  acc = overPremul(acc, vec3(0.0), shadowAlpha * gDay);
  gSolid = 0.0;
  return encodeLightOverBackdrop(acc, p);
}
// The slab's face (display colour c): dark in a dark room, a faint glow spilling out of the holes, an arris catching it.
vec3 lightLightBoxSlab(vec3 c, vec2 p, vec2 m, float mainCover) {
  describeLightWall(p, m);
  float s = sdfAt(p);
  int kind = uLayerKind[uMainLayer];
  float env = mix(0.045, 1.0, gDay);
  float I = measureHaloIntensity();
  vec3 lin = convertToLinear(c);
  vec3 f0 = uLayerColor[uMainLayer];
  vec3 albedo = kind == 6 ? convertToLinear(woodAlbedo(m, f0)) : kind == 9 ? convertToLinear(f0) : f0;
  float fromHole = max(-s, 0.0) / uK;
  float holeRim = 1.0 - smoothstep(0.0, 0.7 * uK, -s);
  float outerRim = 1.0 - smoothstep(0.0, 0.7 * uK, rectSigned(p));
  vec3 face = lin * env + albedo * HALO_WARM_WHITE * I * (0.12 * exp(-fromHole / 1.2) + 0.9 * holeRim * holeRim + 0.25 * outerRim * outerRim);
  if (kind == 9) face += convertToLinear(f0) * HALO_WARM_WHITE * 0.2;
  return convertToDisplay(mix(composeLightBoxUnderFace(p, m), face, mainCover));
}

/** Backlight, around the letters: the halo on the wall, the letters' returns, and (in daylight only) their shadow. */
vec4 shadeBacklitSurroundings(vec2 p, vec2 m, float shadowAlpha) {
  if (uReversed == 1) return shadeLightBoxSurroundings(p, m, shadowAlpha);
  describeLightWall(p, m);
  vec4 acc = composeAddedLightOverBackdrop(computeBacklitHalo(p, m));
  acc = overPremul(acc, vec3(0.0), shadowAlpha * gDay);
  vec4 ret = traceBacklitReturn(p, m);
  acc = vec4(ret.rgb + acc.rgb * (1.0 - ret.a), ret.a + acc.a * (1.0 - ret.a));
  gSolid = ret.a;
  return encodeLightOverBackdrop(acc, p);
}
/**
 * Backlight, on the box's pieces (display colour c): the letters' faces go dark in a dark room and their arris
 * mirrors the halo; a back plate under them takes the halo; the returns show over the plate.
 */
vec3 lightBacklitPieces(vec3 c, vec2 p, vec2 m, float mainCover) {
  if (uReversed == 1) return lightLightBoxSlab(c, p, m, mainCover);
  describeLightWall(p, m);
  float s = sdfAt(p);
  int kind = uLayerKind[uMainLayer];
  float env = mix(0.045, 1.0, gDay);
  float I = measureHaloIntensity();
  vec3 lin = convertToLinear(c);
  // Face: a small rounded arris whose normal tilts toward the lit wall mirrors the halo as a thin line.
  float bevel = 1.0 - smoothstep(0.0, 0.7 * uK, s);
  vec3 f0 = uLayerColor[uMainLayer];
  vec3 rim = kind == 6 ? convertToLinear(woodAlbedo(m, f0)) * 0.5 : kind == 9 ? convertToLinear(f0) * 0.8 : f0 * 2.2;
  vec3 G = computeBacklitHalo(p, m);
  vec3 face = lin * env + rim * HALO_WARM_WHITE * I * bevel * bevel;
  // Glass lets the halo behind it through.
  if (kind == 9) face += convertToLinear(f0) * mapTone(G) * 0.35;
  // Under the letters' edge: a back plate lit by the halo, or the lit wall. The returns stand on it.
  vec3 plate;
  if (uMainLayer > 0) plate = lin * (env + gWallAlbedo * G * 0.6);
  else { vec4 wall = composeAddedLightOverBackdrop(G); plate = wall.rgb + gBlin * (1.0 - wall.a); }
  vec4 ret = traceBacklitReturn(p, m);
  plate = ret.rgb + plate * (1.0 - ret.a);
  return convertToDisplay(mix(plate, face, mainCover));
}
`;
