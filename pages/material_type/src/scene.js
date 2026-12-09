// The scene: a backdrop and text boxes. Each box has its own text, font, size, material and back plate.
import { ACRYLIC_COLORS, isLightMaterial, MATERIAL_KINDS, MATERIAL_PANEL_RULES, PLATE_OFFSET_RANGE_MM, listContourColors, listContourKinds, MATERIAL_COLORS } from "./materials.js";
import { measureGlowReachMm } from "./light.js";
export const WOOD_CUTS = ["straight", "cathedral", "knotty"];
export const FONTS = [
    { id: "graduate", label: "Graduate", family: "Graduate", weight: 400 },
    { id: "oswald", label: "Oswald", family: "Oswald", weight: 700 },
    { id: "staatliches", label: "Staatliches", family: "Staatliches", weight: 400 },
    { id: "barlow", label: "Barlow Condensed", family: "Barlow Condensed", weight: 600 },
    { id: "bebas", label: "Bebas Neue", family: "Bebas Neue", weight: 400 },
    { id: "alfa", label: "Alfa Slab One", family: "Alfa Slab One", weight: 400 },
    { id: "bungee", label: "Bungee", family: "Bungee", weight: 400 },
    { id: "rye", label: "Rye", family: "Rye", weight: 400 },
    { id: "pacifico", label: "Pacifico", family: "Pacifico", weight: 400 },
    { id: "lobster", label: "Lobster", family: "Lobster", weight: 400 },
    { id: "fredoka", label: "Fredoka", family: "Fredoka", weight: 700 },
    { id: "anton", label: "Anton", family: "Anton", weight: 400 },
    // Monoline faces: one stroke width throughout, so glass neon follows them cleanly.
    { id: "sacramento", label: "Sacramento", family: "Sacramento", weight: 400 },
    { id: "comfortaa", label: "Comfortaa", family: "Comfortaa", weight: 700 },
];
export function findFontById(id) {
    return FONTS.find((f) => f.id === id) ?? FONTS[0];
}
/** The layers of a box, bottom first, and which one is the main material: a back plate under it, if any. */
export function stackBoxLayers(box) {
    const main = { kind: box.material, color: box.color, offsetMm: 0 };
    if (box.reversed)
        return { layers: [{ ...main, offsetMm: measureSlabMarginMm(box), rectangle: true }], mainLayer: 0 };
    if (box.contour.kind === "plate")
        return { layers: [{ kind: box.material, color: box.contour.color, offsetMm: box.contour.widthMm, rectangle: box.contour.plateShape === "rectangle" }, main], mainLayer: 1 };
    return { layers: [main], mainLayer: 0 };
}
/** How far the box's pieces reach outside the letters. */
export function measureOutsetMm(box) {
    if (box.reversed)
        return measureSlabMarginMm(box);
    return box.contour.kind === "plate" ? box.contour.widthMm : 0;
}
/** How far the box's light (glow, halo) reaches past its pieces, mm; 0 for unlit boxes. */
export function measureBoxGlowReachMm(box) {
    return measureGlowReachMm(box.material, box.sizeMm, !!box.backlight, !!box.reversed);
}
/** How far a reversed box's slab reaches past its letters: about a third of the letter height. */
export function measureSlabMarginMm(box) {
    return Math.max(6, Math.round(box.sizeMm * 0.3));
}
let nextId = 1;
export function createTextBox(fx, fy, like) {
    const base = like ?? {
        id: 0, text: "", fontId: "graduate", sizeMm: 60, fx, fy, material: "metal", color: "#ffc356",
        contour: { kind: "plate", color: "#5e3d2a", widthMm: 8, plateShape: "rectangle" },
    };
    return { ...structuredClone(base), id: nextId++, text: "", fx, fy, sizeMm: base.sizeMm };
}
const STORAGE_KEY = "material-type-rigid:scene";
export function loadScene() {
    try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (raw) {
            const scene = JSON.parse(raw);
            if (scene.boxes?.length) {
                nextId = Math.max(...scene.boxes.map((b) => b.id)) + 1;
                for (const b of scene.boxes)
                    if (!MATERIAL_KINDS.includes(b.material))
                        b.material = "wood";
                scene.boxes.forEach((b) => fitContourToMaterial(b, true));
                return scene;
            }
        }
    }
    catch { /* fall through to the default scene */ }
    return createDefaultScene();
}
/** The first-visit scene: "Material" in pink glass neon on a clear plate, over "TYPE" on a white letterboard. */
function createDefaultScene() {
    const neon = createTextBox(0.5, 0.344);
    Object.assign(neon, { text: "Material", fontId: "graduate", sizeMm: 60, material: "neon", color: "#ff61c2" });
    neon.contour = { kind: "plate", color: "#eef4f5", widthMm: 10, plateShape: "cutout" };
    const board = createTextBox(0.5, 0.72);
    Object.assign(board, { text: "TYPE", fontId: "oswald", sizeMm: 39, material: "letterboard", color: "#16171a" });
    board.contour = { kind: "none", color: "#a3141a", widthMm: 10, plateShape: "cutout" };
    return { backdropColor: "#23252b", lightAngleDeg: 235, boxes: [neon, board] };
}
export function saveScene(scene) {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(scene));
}
const sameColor = (a, b) => a.toLowerCase() === b.toLowerCase();
/** Changes a box's material; its colour and contour follow when the old ones do not fit the new material. */
export function changeBoxMaterial(box, kind) {
    const palette = MATERIAL_COLORS[kind];
    if (!palette.some((s) => sameColor(s.color, box.color)))
        box.color = palette[0].color;
    const wasLight = isLightMaterial(box.material);
    box.material = kind;
    if (!MATERIAL_PANEL_RULES[kind].letters)
        box.reversed = false;
    // A letterboard reads best in a condensed sans: switch to Oswald, once, from the default face.
    if (kind === "letterboard" && box.fontId === "graduate")
        box.fontId = "oswald";
    // Light materials hang on a clear acrylic plate cut around the letters, like the real signs.
    if (isLightMaterial(kind) && !wasLight)
        box.contour = { ...box.contour, kind: "plate", color: ACRYLIC_COLORS[0].color, plateShape: "cutout", widthMm: Math.max(box.contour.widthMm, 10) };
    fitContourToMaterial(box);
}
/**
 * Keeps the contour valid for the material: an allowed kind, an offset in range and, unless `keepColor` (a saved
 * custom colour), one of the material's colours (a plate unlike the letters).
 */
export function fitContourToMaterial(box, keepColor = false) {
    const c = box.contour;
    if (!listContourKinds(box.material).includes(c.kind))
        c.kind = "none";
    const colors = listContourColors(box.material);
    if (!keepColor && !colors.some((s) => sameColor(s.color, c.color)))
        c.color = (colors.find((s) => !sameColor(s.color, box.color)) ?? colors[0]).color;
    c.widthMm = Math.max(PLATE_OFFSET_RANGE_MM[0], Math.min(PLATE_OFFSET_RANGE_MM[1], c.widthMm));
    c.plateShape ??= "cutout";
}
