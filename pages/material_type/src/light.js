// Fixed light defaults (no sliders), from the neon mockup, scaled with letter height: LED neon flex, glass neon (a
// tube along the stroke centre line) and the backlight halo behind solid letters. The shader side is gl/shader-light.ts.
import { isSignMaterial, MATERIAL_PANEL_RULES, parseHexColor } from "./materials.js";
export const LIGHT_MODE_CODE = { none: 0, ledflex: 1, neon: 2, backlight: 3 };
/** The mockup's letters were about 60 mm tall. */
const MOCKUP_CAP_MM = 60;
/** Camera distance for the perspective of side walls and returns (the shader reads it as a uniform). */
export const VIEW_DISTANCE_MM = 900;
const NO_LIGHT = { mode: "none", glowMm: 0, reachMm: 0, tubeMm: 0, depthMm: 0, standoffMm: 0 };
/** The box's light look: LED flex, glass neon, a backlight halo, or none. */
export function measureLightLook(kind, sizeMm, backlight, reversed) {
    const s = Math.max(0.2, Math.min(2.5, sizeMm / MOCKUP_CAP_MM));
    if (kind === "ledflex")
        return { ...NO_LIGHT, mode: "ledflex", glowMm: 11 * s, reachMm: 40 * s, depthMm: 16 * s };
    if (kind === "neon")
        return { ...NO_LIGHT, mode: "neon", glowMm: 16 * s, reachMm: 45 * s, tubeMm: Math.max(2.5, Math.min(9, 0.075 * sizeMm)) };
    // A letterboard's Backlight lights its panel from inside (gl/sign-renderer.ts), not the halo.
    if (backlight && MATERIAL_PANEL_RULES[kind].backlight && !isSignMaterial(kind)) {
        // Reversed: a light box. A diffuser behind the slab glows through the letter holes; the halo comes from the slab's edge.
        const standoffMm = (reversed ? 22 : 30) * s;
        // The halo footprint shifts with perspective (up to about a third of the stand-off at the screen's edges).
        return { ...NO_LIGHT, mode: "backlight", glowMm: 18 * s, reachMm: 50 * s + 0.45 * standoffMm, standoffMm };
    }
    return NO_LIGHT;
}
/** How far (mm, past the letters and plate) the box's light reaches; 0 for unlit boxes. */
export function measureGlowReachMm(kind, sizeMm, backlight, reversed) {
    return measureLightLook(kind, sizeMm, backlight, reversed).reachMm;
}
/** Glass neon follows the stroke centre line (the skeleton distance field) next to the SDF. */
export function needsSkeletonField(kind) {
    return kind === "neon";
}
/**
 * Glass neon realism (neon-realism-research.html, rules 1, 4, 5), in tube diameters D unless named otherwise. The CPU
 * (neon-fixtures.ts) and the shader (gl/shader-light.ts) read the same numbers.
 */
export const GLASS_NEON_RULES = {
    /** Centre-line bend radius: inner radius >= 1 D. */
    bendRadiusD: 1.5,
    /** Short darkened end (plus the rounded tip, about 0.35 D more) where the tube bends back through the backer, then the light fades in over this length. */
    electrodeD: 0.15,
    fadeD: 0.8,
    /** The dark end narrows to this width as it turns away into the backer. */
    electrodeWidth: 0.72,
    /** How far past the tube the dark end still dims the tube's own bloom. */
    glowDimD: 1.2,
    /** Tube distance from the backer (44 mm posts on a 12 mm tube), and wall shadow offset per mm of it. */
    standoffD: 3.6,
    shadowSlope: 0.55,
    /** Support clip band width; spacing in cap heights (about one per letter); first clip this far past the fade. */
    clipWidthD: 0.15,
    clipSpacingCap: 0.95,
    electrodeClipD: 0.9,
    /** The axis field (texture G) reads about 0.72x the true distance to the centre line: the shader scales it back. */
    axisFieldScale: 1.36,
};
/**
 * LED flex: the strip bends no tighter than 3-5 widths, far more than a glyph's corners allow, so its face rounds its
 * corners by blurring the distance field over most of a stroke half width (more would fade thin strokes and fill gaps).
 */
export const LED_FLEX_RULES = {
    roundHalfWidths: 0.45,
    roundThinHalfWidths: 0.5,
    /** Acrylic bridges between neighbouring letters of a word: centre height above the baseline and half height. */
    bridgeCentreCap: 0.3,
    bridgeHalfHeightCap: 0.12,
};
/**
 * Glass neon colour families (neon-realism-research.html, rules 9 and 11): neon gas in clear glass glows red or
 * orange and strikes at once; every other colour is a mercury tube behind phosphor, milky when off, slow to warm up.
 */
export function isClearNeonColour(hex) {
    const [r, g, b] = parseHexColor(hex);
    return r > 0.8 && g < 0.55 && b < 0.35;
}
