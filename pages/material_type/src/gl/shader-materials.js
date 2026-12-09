// GLSL for every surface: noise, the backdrop, brick, wood with its three cuts, and metal's studio reflections.
// Brick and wood port the research explorations (brick.html, wood-explorer) from 3D to a flat 2D cut, in
// millimetres; metal swaps the HDR world for a procedural studio.
export const MATERIALS_GLSL = /* glsl */ `
const float PI = 3.14159265;

// ---------- noise ----------
float hash2(ivec2 c, int seed) {
  uint h = (uint(c.x) * 374761393u) ^ (uint(c.y) * 668265263u) ^ (uint(seed) * 1442695041u);
  h = (h ^ (h >> 13u)) * 1274126177u;
  h ^= h >> 16u;
  return float(h) / 4294967296.0;
}
float valueNoise(vec2 x, int seed) {
  vec2 i = floor(x), f = x - i;
  vec2 u = f * f * (3.0 - 2.0 * f);
  ivec2 c = ivec2(i);
  float a = hash2(c, seed), b = hash2(c + ivec2(1, 0), seed), d = hash2(c + ivec2(0, 1), seed), e = hash2(c + ivec2(1, 1), seed);
  return (a + (b - a) * u.x + (d - a) * u.y + (a - b - d + e) * u.x * u.y) * 2.0 - 1.0;
}
float smoothNoise(vec2 x, int seed) {
  return 0.7 * valueNoise(x, seed) + 0.3 * valueNoise(x * 2.03 + vec2(5.1, 1.7), seed + 17);
}

// ---------- backdrop: a matte painted surface the letters stand on ----------
float backdropPattern(vec2 m) {
  return 1.0 + 0.012 * smoothNoise(m / 9.0, 5) + 0.01 * valueNoise(m / 0.35, 11);
}

// ---------- brick (running bond, sizes in mm) ----------
// Each brick is its own fired piece: a slightly different size, a flat, slightly tilted face with crisp, chipped
// arrises, its own clay batch and fire flash. Joints are recessed, tooled concave, sandy mortar.
// Mortar: smooth, light cement with only soft, low-frequency patches. x: albedo factor, y: height (mm, around 0).
vec2 mortarAt(vec2 m) {
  float patchy = smoothNoise(m * 0.25, 84);
  float soft = valueNoise(m * 1.2, 85);
  return vec2(0.94 + 0.06 * patchy + 0.03 * soft, 0.015 * soft);
}
struct Brick { float clay; float height; float pit; vec2 cell; float edge; };
const float BRICK_W = 20.0, BRICK_H = 6.4, BRICK_JOINT = 0.85;
Brick brickAt(vec2 m) {
  float row = floor(m.y / BRICK_H);
  vec2 tile = vec2(m.x / BRICK_W + 0.5 * mod(row, 2.0) + 0.1 * (hash2(ivec2(0, int(row)), 60) - 0.5), m.y / BRICK_H);
  vec2 cell = floor(tile), f = fract(tile);
  ivec2 ic = ivec2(cell);
  // Distance to the brick's own edges (mm), each side nudged so joints are not ruler-straight.
  float l = f.x * BRICK_W - 0.3 * hash2(ic, 51), r = (1.0 - f.x) * BRICK_W - 0.3 * hash2(ic, 52);
  float t = f.y * BRICK_H - 0.15 * hash2(ic, 53), btm = (1.0 - f.y) * BRICK_H - 0.15 * hash2(ic, 54);
  float d = min(min(l, r), min(t, btm));
  // A softly irregular outline and the odd chipped corner.
  // Irregular arrises at a medium scale (worn, uneven), not a fine speckle.
  float wobble = 0.16 * smoothNoise(m * 0.55, 61) + 0.06 * valueNoise(m * 1.4, 49);
  float chip = smoothstep(0.62, 0.9, smoothNoise(m * 0.45 + cell * 7.1, 62)) * (1.0 - smoothstep(0.3, 1.8, d)) * 1.0;
  float edge = d - BRICK_JOINT * 0.5 + wobble - chip;
  float clay = smoothstep(-0.12, 0.12, edge);
  // Rare, soft firing pits.
  vec2 pg = m / 1.6, pc = floor(pg);
  vec2 centre = 0.25 + 0.5 * vec2(hash2(ivec2(pc), 63), hash2(ivec2(pc), 64));
  float pit = step(0.975, hash2(ivec2(pc), 65)) * (1.0 - smoothstep(0.05, 0.25, length(fract(pg) - centre)));
  // Mortar: recessed and tooled slightly concave.
  float across = clamp(-edge / (BRICK_JOINT * 0.5), 0.0, 1.0);
  float mortarH = 0.8 - 0.02 * sqrt(max(0.0, 1.0 - across * across)) + mortarAt(m).y;
  // A flat face, slightly tilted per brick, with soft undulation; it drops straight to the joint (hairline arris).
  vec2 tilt = vec2(hash2(ic, 55), hash2(ic, 56)) - 0.5;
  vec2 local = (f - 0.5) * vec2(BRICK_W, BRICK_H);
  // Soft undulation plus mid (pocked) and fine (sanded) roughness.
  float face = 0.92 + 0.005 * dot(tilt, local) + 0.012 * smoothNoise(m * 0.35, 58) + 0.012 * smoothNoise(m * 1.3, 48) + 0.007 * valueNoise(m * 3.5, 47);
  float clayH = face * mix(0.95, 1.0, smoothstep(0.0, 0.3, edge)) - 0.05 * pit - 0.08 * chip;
  return Brick(clay, mix(mortarH, clayH, clay), pit, cell, edge);
}
vec3 brickAlbedo(vec2 m, vec3 clayColor) {
  Brick b = brickAt(m);
  ivec2 ic = ivec2(b.cell);
  // Each brick from a different firing: around the chosen clay, toward orange, dark red-brown, purple-grey or pale.
  float pick = hash2(ic, 67), amount = 0.5 + 0.5 * hash2(ic, 72);
  vec3 lum = vec3(dot(clayColor, vec3(0.2126, 0.7152, 0.0722)));
  vec3 variant = pick < 0.3 ? clayColor * vec3(1.3, 1.12, 0.85)     // orange
               : pick < 0.55 ? clayColor * vec3(0.78, 0.66, 0.62)  // dark red-brown
               : pick < 0.72 ? mix(clayColor, lum * vec3(0.95, 0.85, 0.88), 0.6)  // purple-grey
               : pick < 0.82 ? clayColor * vec3(1.25, 1.2, 1.1)    // pale
               : clayColor;
  vec3 clay = mix(clayColor, variant, amount) * (0.92 + 0.16 * hash2(ic, 77));
  // Fire flash: one end of some bricks darker.
  float fx = fract(m.x / BRICK_W + 0.5 * mod(floor(m.y / BRICK_H), 2.0));
  float flashSide = hash2(ic, 73) > 0.5 ? fx : 1.0 - fx;
  clay *= 1.0 - 0.22 * step(0.6, hash2(ic, 74)) * smoothstep(0.5, 1.0, flashSide);
  // Soft blotchy mottling within the face, barely any fine grain.
  clay *= 1.0 + 0.16 * smoothNoise(m * 0.22 + b.cell * 3.3, 68) + 0.07 * smoothNoise(m * 0.7 + b.cell * 1.7, 69) + 0.025 * valueNoise(m * 1.5, 71);
  clay *= 1.0 - 0.2 * b.pit;
  // Mid and fine detail: sandy grain, small dark iron spots, light grog specks.
  clay *= 1.0 + 0.07 * (valueNoise(m * 2.6, 46) - 0.5) + 0.05 * (valueNoise(m * 6.0, 45) - 0.5);
  vec2 sg = m / 0.6, sc = floor(sg);
  vec2 sp = fract(sg) - 0.2 - 0.6 * vec2(hash2(ivec2(sc), 44), hash2(ivec2(sc), 43));
  float spot = 1.0 - smoothstep(0.04, 0.12, length(sp));
  float spotKind = hash2(ivec2(sc), 42);
  clay *= 1.0 - 0.35 * spot * step(0.9, spotKind);
  clay = mix(clay, clay * 1.25 + 0.05, 0.6 * spot * step(spotKind, 0.06));
  clay = mix(clay, vec3(dot(clay, vec3(0.2126, 0.7152, 0.0722))), 0.12);
  // Mortar: light grey-beige cement, darkening slightly into the joint's hollow.
  vec3 mortar = vec3(0.68, 0.67, 0.64) * mortarAt(m).x * (1.0 + 0.08 * (valueNoise(m * 4.5, 41) - 0.5));
  // Faint mortar haze on some brick edges.
  float smear = smoothstep(0.6, 0.85, smoothNoise(m * 0.4, 76)) * (1.0 - smoothstep(0.05, 0.6, b.edge));
  clay = mix(clay, mortar, 0.35 * smear);
  return mix(mortar, clay, b.clay);
}

// ---------- wood (a board, grain along x; port of the wood explorer) ----------
// uWoodCut: 0 straight (quarter-sawn lines), 1 cathedral (flat-sawn arches), 2 knotty (cathedral with knots).
struct Wood { float late; float pore; float fibre; float knot; float tone; };
// Board coordinates: centred on the box, shifted per box so two boxes are cut from different parts of the board.
vec2 convertToBoardCoordinates(vec2 m) { return m - (uWoodOrigin - uViewOrigin) / uK + vec2(uWoodSeed * 211.0, uWoodSeed * 7.0); }
// Growth-ring phase (one unit per year) at board point m; knot (0..1) is the dark core of the nearest knot.
float measureRingPhase(vec2 m, out float knot) {
  const float RING_MM = 3.4;
  float wander = 5.0 * smoothNoise(vec2(m.x / 160.0, 1.3), 81);
  float phase;
  if (uWoodCut == 0) {
    phase = (m.y + wander + 4.0 * smoothNoise(m * vec2(0.004, 0.03), 82)) / (RING_MM * 0.8);
  } else {
    // The board cuts a tapering trunk above its pith: rings meet the face as long arches.
    float pith = 9.0 * smoothNoise(vec2(m.x / 260.0, 3.7), 83);
    float dy = m.y - pith + wander, depth = 10.0;
    float r = sqrt(dy * dy + depth * depth) + 0.09 * m.x + 2.0 * smoothNoise(m * vec2(0.006, 0.035), 84);
    phase = r / RING_MM;
  }
  knot = 0.0;
  if (uWoodCut == 2) {
    vec2 cellSize = vec2(85.0, 55.0), cell = floor(m / cellSize);
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
      ivec2 c = ivec2(cell) + ivec2(i, j);
      if (hash2(c, 87) < 0.35) continue;
      vec2 centre = (vec2(c) + 0.2 + 0.6 * vec2(hash2(c, 88), hash2(c, 89))) * cellSize;
      float R = 3.0 + 5.0 * hash2(c, 90);
      vec2 d = (m - centre) * vec2(0.75, 1.0);
      float r = length(d);
      // Rings swerve around the knot, then circle it.
      float pull = exp(-r * r / (R * R * 9.0));
      phase += pull * 2.2 * sin(atan(d.y, d.x)) + pull * 1.2;
      phase = mix(phase, r / (RING_MM * 0.9) + 17.0 * hash2(c, 91), smoothstep(R * 1.6, R * 0.9, r));
      knot = max(knot, 1.0 - smoothstep(R * 0.45, R * 0.85, r));
    }
  }
  return phase;
}
// Rings per device pixel at m, by finite differences one pixel apart (derivatives are unsafe in the shaders' branches).
// The swerve around knots packs rings far tighter than the straight board does.
float measureRingsPerPixel(vec2 m, float phase) {
  float e = 1.0 / uK, unused;
  vec2 g = vec2(measureRingPhase(m + vec2(e, 0.0), unused), measureRingPhase(m + vec2(0.0, e), unused)) - phase;
  return length(g);
}
Wood woodAt(vec2 m) {
  m = convertToBoardCoordinates(m);
  float knot;
  float phase = measureRingPhase(m, knot);
  // Band limit: as the rings approach one per two pixels, they fade to their mean instead of aliasing into moiré.
  float detail = 1.0 - smoothstep(0.2, 0.45, measureRingsPerPixel(m, phase));
  float year = floor(phase);
  float shift = 0.12 * sin(year * 2.37);
  Wood w;
  // Mean of the late-wood band over a year: about the share of the cycle above the band's midpoint.
  float lateMean = acos(clamp(0.585 + shift, -1.0, 1.0)) / PI;
  w.late = mix(lateMean, smoothstep(0.34 + shift, 0.83 + shift, cos(phase * 2.0 * PI)), detail);
  // Groups of years grow lighter or darker; single years vary a little.
  float group = phase / 12.0;
  w.tone = 0.6 * (mix(hash2(ivec2(int(floor(group)), 0), 92), hash2(ivec2(int(floor(group)) + 1, 0), 92), smoothstep(0.0, 1.0, fract(group))) - 0.5)
         + detail * (0.045 * sin(year * 2.17) + 0.018 * sin(year * 5.13));
  w.fibre = 0.55 * valueNoise(m * vec2(0.04, 0.44), 83) + 0.35 * valueNoise(m * vec2(0.18, 2.0), 84) + 0.2 * valueNoise(m * vec2(0.9, 9.0), 85)
          + 0.4 * smoothNoise(m * vec2(0.01, 0.06), 93);
  vec2 pg = m * vec2(0.9, 3.2), pl = fract(pg) - 0.5;
  w.pore = step(0.76, hash2(ivec2(floor(pg)), 86)) * (1.0 - smoothstep(0.12, 0.3, length(pl * vec2(0.5, 1.6)))) * (1.0 - 0.55 * w.late);
  w.knot = knot;
  return w;
}
vec3 woodAlbedo(vec2 m, vec3 base) {
  Wood w = woodAt(m);
  vec3 c = mix(base * 1.12, base * 0.6, w.late * 0.55);
  c *= 1.0 + 0.5 * w.tone;
  c *= 1.0 + 0.22 * w.fibre;
  c *= 1.0 - 0.38 * w.pore;
  // Knot: a dark, resinous core.
  c = mix(c, base * vec3(0.32, 0.22, 0.16), 0.85 * w.knot);
  // A light finish warms it a touch (amber).
  return c * vec3(1.02, 0.99, 0.94);
}
float woodRelief(vec2 m) {
  Wood w = woodAt(m);
  return 0.03 * w.fibre + 0.025 * w.late - 0.04 * w.pore - 0.05 * w.knot;
}

// ---------- metal: a procedural studio instead of the HDR world ----------
vec3 reflectStudio(vec3 r, float rough) {
  // r.xy is small on flat metal (a camera above the surface): a dark-to-light sweep along the light, two softbox
  // stripes, and the key light itself for steep bevels.
  vec2 L = uToLight, side = vec2(-L.y, L.x);
  float along = dot(r.xy, L), across = dot(r.xy, side);
  float w = 0.09 + rough * 0.3;
  vec3 c = mix(vec3(0.05, 0.05, 0.06), vec3(0.55, 0.56, 0.6), smoothstep(-0.4, 0.45, along + 0.15 * across));
  c += vec3(0.65) * exp(-pow((across - 0.16) / w, 2.0)) * smoothstep(-0.5, 0.2, along);
  c += vec3(0.28, 0.3, 0.36) * exp(-pow((across + 0.24) / (w * 1.4), 2.0));
  c += vec3(2.0, 1.95, 1.85) * exp(-pow((along - 0.55) / (w * 1.6), 2.0));
  c += vec3(0.3) * exp(-pow((along + 0.6) / (w * 2.0), 2.0));
  return c;
}
// A sharper room for polished surfaces: the studio plus a tall window with mullions, slanted, seen across each box
// (q: position in the box, about -0.5..0.5 across it, already bent by the surface normal).
vec3 reflectRoom(vec3 r, vec2 q, float rough) {
  vec3 c = reflectStudio(r, rough);
  float a = 0.45;
  vec2 w = mat2(cos(a), sin(a), -sin(a), cos(a)) * (q - vec2(-0.12, 0.0));
  vec2 half_ = vec2(0.16, 0.9);
  float blur = 0.04 + rough * 0.2;
  vec2 inside = smoothstep(half_ + blur, half_ - blur, abs(w));
  float pane = inside.x * inside.y;
  float bars = max(smoothstep(0.014 + blur, 0.006, abs(w.x)), smoothstep(0.014 + blur, 0.006, abs(fract(w.y * 2.2 + 0.5) - 0.5) / 2.2));
  vec3 sky = mix(vec3(1.0, 1.05, 1.15), vec3(0.75, 0.8, 0.92), smoothstep(-0.16, 0.16, w.x));
  // A second, thinner pane beside it.
  vec2 w2 = w - vec2(0.3, 0.0);
  float pane2 = smoothstep(0.06 + blur, 0.06 - blur, abs(w2.x)) * inside.y;
  return mix(c, sky * (1.0 - 0.35 * bars), 0.45 * max(pane, 0.7 * pane2));
}
float metalGrooves(vec2 m) {
  // Linear brushing along x plus sparse scratches.
  float brush = 0.6 * valueNoise(m * vec2(0.25, 22.0), 91) + 0.4 * valueNoise(m * vec2(0.6, 55.0), 92);
  vec2 sg = m / 6.0, sc = floor(sg);
  float a = (hash2(ivec2(sc), 93) - 0.5) * 1.2;
  vec2 dir = vec2(cos(a), sin(a)), d = (fract(sg) - 0.5) * 6.0;
  float scratch = step(0.55, hash2(ivec2(sc), 94)) * (1.0 - smoothstep(0.02, 0.07, abs(dot(d, vec2(-dir.y, dir.x))))) * step(abs(dot(d, dir)), 2.2);
  return brush - 2.0 * scratch;
}

`;
