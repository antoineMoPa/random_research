// Materials a letter can be cut from (brick, wood, metal), the back plate around it, and how each piece stands on
// the backdrop. Surface patterns live in the fragment shader (gl/shader-materials.ts); light materials (neon, LED
// flex) in gl/shader-light.ts; signs (letterboard, departure board) in signs.ts.
import { DEPARTURE_COLORS, LETTERBOARD_COLORS } from "./signs.js";
export const LAYER_PROFILES = {
    brick: { label: "Brick", thicknessMm: 2.6, rollMm: 0.25, puff: 0, edgeSoftMm: 0.08, fuzzMm: 0.07, wobbleMm: 0.02, wobbleWavelengthMm: 30, sheen: 0.04 },
    wood: { label: "Wood", thicknessMm: 2.4, rollMm: 1.1, puff: 0.06, edgeSoftMm: 0.08, fuzzMm: 0.02, wobbleMm: 0.01, wobbleWavelengthMm: 30, sheen: 0.3 },
    metal: { label: "Metal", thicknessMm: 1.8, rollMm: 0.8, puff: 0.04, edgeSoftMm: 0.05, fuzzMm: 0, wobbleMm: 0, wobbleWavelengthMm: 30, sheen: 0 },
    glass: { label: "Glass", thicknessMm: 3.2, rollMm: 1.5, puff: 0.12, edgeSoftMm: 0.04, fuzzMm: 0, wobbleMm: 0, wobbleWavelengthMm: 30, sheen: 0 },
    mirror: { label: "Mirror", thicknessMm: 1.4, rollMm: 1.0, puff: 0, edgeSoftMm: 0.04, fuzzMm: 0, wobbleMm: 0, wobbleWavelengthMm: 30, sheen: 0 },
    // Light materials have their own shading (gl/shader-light.ts): only the label is used.
    neon: { label: "Neon", thicknessMm: 0, rollMm: 1, puff: 0, edgeSoftMm: 0.04, fuzzMm: 0, wobbleMm: 0, wobbleWavelengthMm: 30, sheen: 0 },
    ledflex: { label: "LED flex", thicknessMm: 0, rollMm: 1, puff: 0, edgeSoftMm: 0.04, fuzzMm: 0, wobbleMm: 0, wobbleWavelengthMm: 30, sheen: 0 },
    // Signs have their own programs (gl/sign-renderer.ts): only the label is used.
    letterboard: { label: "Letterboard", thicknessMm: 0, rollMm: 1, puff: 0, edgeSoftMm: 0.04, fuzzMm: 0, wobbleMm: 0, wobbleWavelengthMm: 30, sheen: 0 },
    departure: { label: "Departure", thicknessMm: 0, rollMm: 1, puff: 0, edgeSoftMm: 0.04, fuzzMm: 0, wobbleMm: 0, wobbleWavelengthMm: 30, sheen: 0 },
};
export const MATERIAL_GROUPS = [
    { label: "Solid", kinds: ["brick", "wood", "metal", "glass", "mirror"] },
    { label: "Light", kinds: ["neon", "ledflex"] },
    { label: "Signs", kinds: ["letterboard", "departure"] },
];
export const MATERIAL_KINDS = MATERIAL_GROUPS.flatMap((g) => g.kinds);
/** Index of each material model in the fragment shader (signs are drawn by their own programs). */
export const LAYER_SHADER_INDEX = { brick: 5, wood: 6, metal: 7, glass: 9, mirror: 10, neon: 11, ledflex: 12, letterboard: 13, departure: 14 };
export const MATERIAL_PANEL_RULES = {
    brick: { letters: true, backlight: false, backPlate: false, woodCut: false },
    wood: { letters: true, backlight: true, backPlate: true, woodCut: true },
    metal: { letters: true, backlight: true, backPlate: true, woodCut: false },
    glass: { letters: true, backlight: true, backPlate: true, woodCut: false },
    mirror: { letters: true, backlight: true, backPlate: true, woodCut: false },
    neon: { letters: false, backlight: false, backPlate: true, woodCut: false },
    ledflex: { letters: false, backlight: false, backPlate: true, woodCut: false },
    // Letterboard: Backlight lights the panel from inside (its night look), not the halo.
    letterboard: { letters: false, backlight: true, backPlate: false, woodCut: false },
    departure: { letters: false, backlight: false, backPlate: false, woodCut: false, lockedFontNote: "Departure board uses its own 5×7 pixel font." },
};
/** Light materials emit their own light: glow on the wall, no room-lit relief. */
export function isLightMaterial(kind) {
    return kind === "neon" || kind === "ledflex";
}
/** Signs bring their own panel or board, drawn by gl/sign-renderer.ts. */
export function isSignMaterial(kind) {
    return kind === "letterboard" || kind === "departure";
}
/** Colours offered per material: clay for brick, species for wood, alloys for metal. */
export const MATERIAL_COLORS = {
    brick: [{ label: "Red clay", color: "#82301f" }, { label: "Buff", color: "#b98b5c" }, { label: "Brown", color: "#5b3326" }, { label: "Grey", color: "#6e6a66" }],
    wood: [{ label: "Maple", color: "#d6ac70" }, { label: "Oak", color: "#bf8a53" }, { label: "Cherry", color: "#a35f3a" }, { label: "Walnut", color: "#5e3d2a" }],
    // Metal colours are F0 reflectance (from the metal exploration's presets).
    metal: [{ label: "Gold", color: "#ffc356" }, { label: "Silver", color: "#f8f5e9" }, { label: "Copper", color: "#f3a389" }, { label: "Steel", color: "#8f9194" }, { label: "Bronze", color: "#b27538" }],
    // Glass colours are the tint seen through it; mirror colours are the silvering's F0.
    glass: [{ label: "Clear", color: "#dfeeee" }, { label: "Bottle", color: "#2f8a5a" }, { label: "Cobalt", color: "#2a5bd7" }, { label: "Amber", color: "#d08a2a" }, { label: "Smoke", color: "#5a5e66" }],
    mirror: [{ label: "Silver", color: "#f2f2ef" }, { label: "Gold", color: "#ffd890" }, { label: "Rose", color: "#f4bfae" }, { label: "Smoke", color: "#7a7e86" }],
    // Light colours are the emitted hue (display sRGB; the shader linearises them).
    neon: listLightColors(),
    ledflex: listLightColors(),
    letterboard: LETTERBOARD_COLORS,
    departure: DEPARTURE_COLORS,
};
/** Neon and LED flex colours, from the neon mockup's emissive hues. */
function listLightColors() {
    return [
        { label: "Pink", color: "#ff61c2" }, { label: "Orange", color: "#ff692b" }, { label: "Red", color: "#ff332b" },
        { label: "Cyan", color: "#48daff" }, { label: "Green", color: "#59ff7a" }, { label: "Warm white", color: "#ffd6a1" },
    ];
}
/** The back plate of a light material: clear acrylic. */
export const ACRYLIC_COLORS = [{ label: "Clear acrylic", color: "#eef4f5" }];
/** The colour each material's tile is rendered in. */
export const TILE_COLORS = { brick: "#82301f", wood: "#bf8a53", metal: "#f8f5e9", glass: "#2a5bd7", mirror: "#f2f2ef", neon: "#ff61c2", ledflex: "#ff692b", letterboard: "#16171a", departure: "#ffe014" };
/** Brick is just brick; wood and metal can stand on a back plate. */
export function listContourKinds(material) {
    return MATERIAL_PANEL_RULES[material].backPlate ? ["none", "plate"] : ["none"];
}
export function listContourColors(material) {
    return isLightMaterial(material) ? ACRYLIC_COLORS : MATERIAL_COLORS[material];
}
/** Backdrops the letters stand on: dark studio, light paper, white. */
export const BACKDROP_COLORS = [{ label: "Dark", color: "#23252b" }, { label: "Light", color: "#e4e0d8" }, { label: "White", color: "#f4f2ee" }];
export const PLATE_OFFSET_RANGE_MM = [2, 24];
export const CONTOUR_LABELS = { none: "None", plate: "Plate" };
/** Parses #rrggbb into 0..1 channels. */
export function parseHexColor(hex) {
    const h = hex.replace("#", "");
    return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
}
