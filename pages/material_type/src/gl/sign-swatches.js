// Swatch passes for the sign materials: a piece of letterboard with one letter tile, a corner of a departure board
// with two lit characters. Drawn by gl/swatches.ts through the same renderer as the other swatches.
import { computeSignedDistance, drawLayoutCoverage } from "../mask.js";
import { describeDepartureHue, describeLetterColour, layoutDepartureText, layoutLetterboardText, measureDepartureGeometry, measureLetterboardGeometry, packDeparturePixels } from "../signs.js";
const SWATCH_FONT = { family: "Oswald", weight: 700 };
/** The letterboard swatch's font is ready: until then its tile is not cached. */
export function isSignSwatchFontReady() {
    return document.fonts.check(`${SWATCH_FONT.weight} 40px "${SWATCH_FONT.family}"`);
}
/** Starts loading the letterboard swatch's font. */
export function loadSignSwatchFont() {
    return document.fonts.load(`${SWATCH_FONT.weight} 40px "${SWATCH_FONT.family}"`).catch(() => null);
}
/** A swatch pass of `kind` in `color`, filling a `size` px square inset by `inset`; `texture` receives the letter's field. */
export function describeSignSwatchPass(kind, color, size, inset, renderer, texture) {
    const placement = { originX: 0, originY: 0, spanX: size, spanY: size };
    const request = { family: SWATCH_FONT.family, weight: SWATCH_FONT.weight, letterSpacingPx: 0, maxWidth: size * 4, centerX: size / 2, centerY: size / 2 };
    if (kind === "departure") {
        const layout = layoutDepartureText({ ...request, text: "A1", capPx: 7 * 5 });
        const geometry = measureDepartureGeometry(layout);
        const sign = { kind, geometry, pixels: packDeparturePixels(layout, geometry), hue: describeDepartureHue(color), dpr: 1 };
        return { texture, placement, layers: [], mainLayer: 0, sign };
    }
    const layout = layoutLetterboardText({ ...request, text: "A", capPx: size * 0.36 });
    const field = computeSignedDistance(drawLayoutCoverage(layout, { x: 0, y: 0, width: size, height: size }, 1));
    renderer.updateSdfTexture(texture, field.data, null, 0, 0, size, size);
    const g = measureLetterboardGeometry(layout);
    const frame = g.frame * 0.6;
    const face = { x0: inset + frame, y0: inset + frame, x1: size - inset - frame, y1: size - inset - frame };
    const geometry = { ...g, face, frame, slab: { x0: inset, y0: inset, x1: size - inset, y1: size - inset }, shadowReach: inset * 0.8 };
    const sign = { kind, texture, placement, geometry, colour: describeLetterColour(color), lit: false, dpr: 1 };
    return { texture, placement, layers: [], mainLayer: 0, sign };
}
