// GLSL for LED flex's connector wires (led-wires.ts): each connection is a pair of thin bare tinned-copper strands on
// the wall, behind the clear acrylic and under the strips; the power lead is the same pair in a clear jacket. The
// texture's B channel holds the distance to the jumpers' centre lines, A to the leads' (device px). The strands'
// spacing wanders with a little noise. Daylight: a thin specular line and a faint tiny shadow. Dark: they catch the
// neighbouring glow as a coloured glint. Needs: uSdf, uSdfOrigin, uSdfSize, uK, uToLight, gDay, overPremul,
// measurePlateSigned, smoothNoise, valueNoise (shader-light.ts, shader-materials.ts, shader.ts).
export const LED_WIRES_GLSL = /* glsl */ `
// ---------- LED flex connector wires (behind the acrylic, under the strips) ----------
vec2 readLedWirePairs(vec2 p) {
  vec2 uv = (p - uSdfOrigin) / uSdfSize;
  if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) return vec2(1e4);
  return texture(uSdf, uv).ba;
}
// Half the gap between a pair's strands (mm) at m: about 0.6 mm, wandering along the wire.
float measureStrandHalfGap(vec2 m, float base) {
  return base * (1.0 + 0.3 * smoothNoise(m / 7.0, 41) + 0.12 * valueNoise(m / 2.2, 42));
}
// One bare metal strand pair (d: mm from the centre line, n: direction away from it): coverage and linear colour.
vec4 shadeStrandPair(float d, vec2 n, vec2 m, vec3 G, float halfGap, float r) {
  float t = d - measureStrandHalfGap(m, halfGap);
  float cover = clamp((r - abs(t)) * uK + 0.5, 0.0, 1.0);
  if (cover <= 0.0) return vec4(0.0);
  float u = clamp(t / r, -1.0, 1.0);
  vec3 N = normalize(vec3(n * u, sqrt(max(1.0 - u * u, 0.0)) + 0.05));
  vec3 L = normalize(vec3(uToLight * 0.8, 0.6)), H = normalize(L + vec3(0.0, 0.0, 1.0));
  float spec = pow(max(dot(N, H), 0.0), 40.0);
  float diff = max(dot(N, L), 0.0);
  // The strips are mostly above the wires: the strand's upper side mirrors their light.
  float glint = pow(max(dot(N, normalize(vec3(0.0, -0.8, 0.6))), 0.0), 8.0);
  vec3 metal = vec3(0.62, 0.62, 0.6);
  vec3 c = metal * (vec3(0.02) + gDay * (0.3 + 0.5 * diff)) + spec * vec3(mix(0.15, 1.0, gDay));
  c += metal * G * (0.25 + 1.4 * glint);
  return vec4(c, cover);
}
vec4 shadeLedWires(vec4 acc, vec2 p, vec2 m, vec3 G) {
  vec2 w = readLedWirePairs(p);
  vec2 wS = readLedWirePairs(p - vec2(0.3, 0.8) * uK);
  if (min(min(w.x, w.y), min(wS.x, wS.y)) > 2.5 * uK) return acc;
  vec2 dm = w / uK, sm = wS / uK;
  // A faint, tiny shadow of the strands (and of the lead's jacket) on the wall.
  float sh = exp(-pow((sm.x - measureStrandHalfGap(m, 0.6)) / 0.3, 2.0)) + exp(-pow((sm.y - measureStrandHalfGap(m, 0.7)) / 0.35, 2.0)) + 0.5 * (1.0 - smoothstep(1.0, 1.6, sm.y));
  acc = overPremul(acc, vec3(0.0), 0.06 * gDay * clamp(sh, 0.0, 1.0));
  float inPlate = clamp(measurePlateSigned(p) + 0.5, 0.0, 1.0);
  vec2 gx = readLedWirePairs(p + vec2(1.0, 0.0)) - readLedWirePairs(p - vec2(1.0, 0.0));
  vec2 gy = readLedWirePairs(p + vec2(0.0, 1.0)) - readLedWirePairs(p - vec2(0.0, 1.0));
  // The lead's clear jacket: a faint body, bright thin rims, lit by the glow.
  if (dm.y < 1.5) {
    float rim = exp(-pow((dm.y - 1.25) / 0.12, 2.0));
    float body = 1.0 - smoothstep(1.2, 1.35, dm.y);
    acc = overPremul(acc, vec3(mix(0.3, 0.95, gDay)) + 0.4 * G, clamp(0.05 * body + mix(0.12, 0.3, gDay) * rim, 0.0, 1.0));
  }
  vec2 gJ = vec2(gx.x, gy.x), gL = vec2(gx.y, gy.y);
  vec4 jumper = shadeStrandPair(dm.x, length(gJ) > 1e-4 ? normalize(gJ) : vec2(0.0), m, G, 0.6, 0.24);
  vec4 lead = shadeStrandPair(dm.y, length(gL) > 1e-4 ? normalize(gL) : vec2(0.0), m, G, 0.7, 0.3);
  vec4 s = lead.a > jumper.a ? lead : jumper;
  if (s.a <= 0.0) return acc;
  // Seen through the clear acrylic: a touch softer.
  return overPremul(acc, s.rgb, s.a * mix(1.0, 0.9, inPlate));
}
`;
