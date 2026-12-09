import { LED_FLEX_RULES } from "./light.js";
import { computeLedWireFields } from "./led-wires.js";
import { blurField, computeSignedDistance } from "./mask.js";
/**
 * The rounding radius from the glyphs' stroke half widths (the SDF on its ridge): most of a typical half width, but
 * never so much that the thinnest strokes (15th percentile) fade.
 */
export function measureLedRounding(raw) {
    const { width: w, height: h, data } = raw;
    const ridge = [];
    for (let y = 1; y < h - 1; y++)
        for (let x = 1; x < w - 1; x++) {
            const i = y * w + x, v = data[i];
            if (v <= 1)
                continue;
            const gx = (data[i + 1] - data[i - 1]) / 2, gy = (data[i + w] - data[i - w]) / 2;
            if (gx * gx + gy * gy < 0.5 * 0.5)
                ridge.push(v);
        }
    if (!ridge.length)
        return { radius: 0 };
    ridge.sort((a, b) => a - b);
    const typical = ridge[Math.floor(ridge.length / 2)], thin = ridge[Math.floor(ridge.length * 0.15)];
    return { radius: Math.min(LED_FLEX_RULES.roundHalfWidths * typical, LED_FLEX_RULES.roundThinHalfWidths * thin) };
}
/**
 * Rounds the outline's corners by blurring the distance field over `radius` texels (three box passes): straight edges
 * stay, convex and concave corners round, and the cost does not grow with the radius.
 */
function roundOutlineCorners(raw, radius, cornerBlur) {
    return blurField(raw, Math.max(cornerBlur, radius), 3);
}
const roundingByFont = new Map();
/**
 * The rounding for a font at a texel scale, measured once on a probe word ("Hamburg": stems, bowls, joins), so it
 * depends on the face and size only, never on the text or on which window is re-rendered.
 */
export function measureFontLedRounding(layout, scale) {
    const key = `${layout.font}|${scale.toFixed(4)}`;
    let rounding = roundingByFont.get(key);
    if (rounding)
        return rounding;
    const probe = "Hamburg", pad = Math.ceil(0.5 * layout.capPx * scale);
    const width = Math.ceil(layout.measure(probe) * scale) + 2 * pad, height = Math.ceil(2.2 * layout.capPx * scale) + 2 * pad;
    const canvas = Object.assign(document.createElement("canvas"), { width, height });
    const g = canvas.getContext("2d", { willReadFrequently: true });
    g.setTransform(scale, 0, 0, scale, pad, pad);
    g.font = layout.font;
    g.fillStyle = "#fff";
    g.fillText(probe, 0, 1.5 * layout.capPx);
    const rgba = g.getImageData(0, 0, width, height).data;
    const coverage = { width, height, data: new Float32Array(width * height) };
    for (let i = 0; i < coverage.data.length; i++)
        coverage.data[i] = rgba[i * 4 + 3] / 255;
    rounding = measureLedRounding(computeSignedDistance(coverage));
    roundingByFont.set(key, rounding);
    return rounding;
}
/**
 * The LED flex fields from the glyphs' unblurred signed distance `raw`: the rounded face, the bridged plate when
 * `plateOffset` (texels) is given, and the connector wires.
 */
export function computeLedFlexFields(raw, layout, compute, scale, plateOffset, cornerBlur, wireScale) {
    const rounding = measureFontLedRounding(layout, scale);
    const face = roundOutlineCorners(raw, rounding.radius, cornerBlur);
    const plate = plateOffset === null ? null : computeBridgedPlateField(face, plateOffset, listLetterBridges(layout, compute, scale));
    const wires = computeLedWireFields(layout, compute, scale, wireScale.cssPxPerMm, wireScale.plateOffsetMm);
    return { face, plate, rounding, wires };
}
/** Rectangles (texels) joining the centres of neighbouring letters of each word, at the bridge height. */
export function listLetterBridges(layout, compute, scale) {
    const out = [];
    const { bridgeCentreCap, bridgeHalfHeightCap } = LED_FLEX_RULES;
    for (const line of layout.lines) {
        const chars = [...line.text];
        const centres = chars.map((ch, j) => {
            if (ch.trim() === "")
                return null;
            const prefix = chars.slice(0, j).join("");
            const pen = prefix ? layout.measure(prefix) + layout.letterSpacingPx : 0;
            return line.x + pen + layout.measure(ch) / 2;
        });
        const yc = line.baseline - bridgeCentreCap * layout.capPx, hh = bridgeHalfHeightCap * layout.capPx;
        for (let j = 0; j + 1 < centres.length; j++) {
            const a = centres[j], b = centres[j + 1];
            if (a == null || b == null)
                continue;
            out.push({ x0: a * scale - compute.x - 0.5, x1: b * scale - compute.x - 0.5, y0: (yc - hh) * scale - compute.y - 0.5, y1: (yc + hh) * scale - compute.y - 0.5 });
        }
    }
    return out;
}
/** Smooth maximum (a rounded union of two signed distances), blending over k. */
function joinSignedSmoothly(a, b, k) {
    const h = Math.max(k - Math.abs(a - b), 0) / k;
    return Math.max(a, b) + (h * h * k) / 4;
}
/**
 * The LED flex acrylic backer (texels, positive inside): the strip outline grown by `offset`, rounded-unioned with
 * bridges between letters so each word is one piece.
 */
export function computeBridgedPlateField(strip, offset, bridges) {
    const { width: w, height: h } = strip;
    const data = new Float32Array(strip.data);
    for (let i = 0; i < data.length; i++)
        data[i] += offset;
    const k = Math.max(1, 0.7 * offset), reach = offset + k + 1;
    for (const b of bridges) {
        const cx = (b.x0 + b.x1) / 2, cy = (b.y0 + b.y1) / 2, hx = Math.abs(b.x1 - b.x0) / 2, hy = Math.abs(b.y1 - b.y0) / 2;
        const x0 = Math.max(0, Math.floor(cx - hx - reach)), x1 = Math.min(w - 1, Math.ceil(cx + hx + reach));
        const y0 = Math.max(0, Math.floor(cy - hy - reach)), y1 = Math.min(h - 1, Math.ceil(cy + hy + reach));
        for (let y = y0; y <= y1; y++)
            for (let x = x0; x <= x1; x++) {
                const qx = Math.abs(x - cx) - hx, qy = Math.abs(y - cy) - hy;
                const ox = Math.max(qx, 0), oy = Math.max(qy, 0);
                const signed = -(Math.sqrt(ox * ox + oy * oy) + Math.min(Math.max(qx, qy), 0));
                const i = y * w + x;
                data[i] = joinSignedSmoothly(data[i], signed + offset, k);
            }
    }
    return { width: w, height: h, data };
}
