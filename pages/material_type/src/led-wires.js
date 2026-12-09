export const LED_WIRE_RULES = {
    /** Slack: the jumper's sag below its straight line, as a cap fraction plus a fraction of its span. */
    sagCap: 0.05,
    sagSpan: 0.12,
    /** Attach points sit this far (cap fractions) inside the glyph's lowest ink: under the strip, hidden by it. */
    bottomBandCap: 0.16,
    attachChunkCap: 0.08,
    /** Ink this far (cap fractions) under the baseline still counts as the letter's bottom; lower is a descender. */
    baselineSlackCap: 0.06,
    /** The lead drops this far (mm) past the plate before it enters the wall. */
    leadDropMm: 3,
    /** How far (mm) from a pair's centre line the field stays exact: strands, jacket and shadow read that far. */
    fieldReachMm: 3,
};
const attachByGlyph = new Map();
/** Centroid of the ink pixels of a column range inside the bottom band (canvas px), or null if none. */
function averageInkInColumns(alpha, w, x0, x1, y0, y1) {
    let sx = 0, sy = 0, n = 0;
    for (let y = y0; y <= y1; y++)
        for (let x = x0; x <= x1; x++) {
            if (alpha[(y * w + x) * 4 + 3] < 128)
                continue;
            sx += x;
            sy += y;
            n++;
        }
    return n ? { x: sx / n, y: sy / n } : null;
}
/**
 * Measures a glyph's attach points once per font and character: the leftmost and rightmost chunks of its lowest ink,
 * where a strip is soldered to its leads. Null for glyphs without ink.
 */
function measureGlyphAttach(layout, ch) {
    const key = `${layout.font}|${layout.capPx}|${ch}`;
    if (attachByGlyph.has(key))
        return attachByGlyph.get(key);
    const cap = layout.capPx, pad = Math.ceil(cap), w = Math.ceil(layout.measure(ch) + 2 * pad), h = Math.ceil(3 * cap);
    const canvas = Object.assign(document.createElement("canvas"), { width: w, height: h });
    const g = canvas.getContext("2d", { willReadFrequently: true });
    g.font = layout.font;
    g.fillStyle = "#fff";
    const baseline = Math.round(2 * cap);
    g.fillText(ch, pad, baseline);
    const rgba = g.getImageData(0, 0, w, h).data;
    let bottom = -1, left = w, right = -1;
    // The lowest ink on the baseline, not a descender's tip: the strip's ends sit where the letter meets its line.
    const lowest = Math.min(h - 1, Math.round(baseline + LED_WIRE_RULES.baselineSlackCap * cap));
    for (let y = lowest; y >= 0 && bottom < 0; y--)
        for (let x = 0; x < w; x++)
            if (rgba[(y * w + x) * 4 + 3] >= 128) {
                bottom = y;
                break;
            }
    if (bottom < 0) {
        attachByGlyph.set(key, null);
        return null;
    }
    const top = Math.max(0, Math.floor(bottom - LED_WIRE_RULES.bottomBandCap * cap));
    for (let y = top; y <= bottom; y++)
        for (let x = 0; x < w; x++) {
            if (rgba[(y * w + x) * 4 + 3] < 128)
                continue;
            left = Math.min(left, x);
            right = Math.max(right, x);
        }
    const chunk = Math.max(1, Math.round(LED_WIRE_RULES.attachChunkCap * cap));
    const a = averageInkInColumns(rgba, w, left, Math.min(right, left + chunk), top, bottom);
    const b = averageInkInColumns(rgba, w, Math.max(left, right - chunk), right, top, bottom);
    const attach = { start: { x: a.x - pad, y: a.y - baseline }, end: { x: b.x - pad, y: b.y - baseline } };
    attachByGlyph.set(key, attach);
    return attach;
}
/**
 * Lists the sign's wires (CSS px): a jumper from each letter's end to the next letter's start along each line (across
 * word gaps too), and a power lead from each line's last letter down past the plate.
 */
function listLedWires(layout, cssPxPerMm, plateOffsetMm) {
    const R = LED_WIRE_RULES, cap = layout.capPx, out = [];
    for (const line of layout.lines) {
        const chars = [...line.text];
        const letters = [];
        let prefix = "";
        for (const ch of chars) {
            const pen = line.x + (prefix ? layout.measure(prefix) + layout.letterSpacingPx : 0);
            prefix += ch;
            const attach = ch.trim() ? measureGlyphAttach(layout, ch) : null;
            if (!attach)
                continue;
            const shift = (q) => ({ x: pen + q.x, y: line.baseline + q.y });
            letters.push({ start: shift(attach.start), end: shift(attach.end) });
        }
        for (let i = 0; i + 1 < letters.length; i++) {
            const a = letters[i].end, b = letters[i + 1].start, span = Math.hypot(b.x - a.x, b.y - a.y);
            const sag = R.sagCap * cap + R.sagSpan * span, reach = 0.35 * Math.max(Math.abs(b.x - a.x), 0.2 * cap);
            out.push({ points: [a, { x: a.x + reach, y: a.y + sag }, { x: b.x - reach, y: b.y + sag }, b], kind: "jumper" });
        }
        const last = letters[letters.length - 1];
        if (last) {
            const a = last.end, drop = Math.max(a.y, line.baseline) + 0.2 * cap + (plateOffsetMm + R.leadDropMm) * cssPxPerMm;
            const e = { x: a.x + 0.25 * cap, y: drop };
            out.push({ points: [a, { x: a.x + 0.2 * cap, y: a.y + 0.02 * cap }, { x: e.x, y: e.y - 0.2 * cap }, e], kind: "lead" });
        }
    }
    return out;
}
/** A point on a cubic Bezier. */
function evaluateCubic(p, t) {
    const u = 1 - t, a = u * u * u, b = 3 * u * u * t, c = 3 * u * t * t, d = t * t * t;
    return { x: a * p[0].x + b * p[1].x + c * p[2].x + d * p[3].x, y: a * p[0].y + b * p[1].y + c * p[2].y + d * p[3].y };
}
/** Writes min(distance to the segment) into the field over the segment's reach (texels). */
function stampWireSegment(field, a, b, reach) {
    const { width: w, height: h, data } = field, out = reach;
    const x0 = Math.max(0, Math.floor(Math.min(a.x, b.x) - out)), x1 = Math.min(w - 1, Math.ceil(Math.max(a.x, b.x) + out));
    const y0 = Math.max(0, Math.floor(Math.min(a.y, b.y) - out)), y1 = Math.min(h - 1, Math.ceil(Math.max(a.y, b.y) + out));
    const dx = b.x - a.x, dy = b.y - a.y, len2 = Math.max(dx * dx + dy * dy, 1e-6);
    for (let y = y0; y <= y1; y++)
        for (let x = x0; x <= x1; x++) {
            const t = Math.min(1, Math.max(0, ((x - a.x) * dx + (y - a.y) * dy) / len2));
            const d = Math.hypot(x - a.x - dx * t, y - a.y - dy * t), i = y * w + x;
            if (d < data[i])
                data[i] = d;
        }
}
/**
 * The wires' fields over the compute window (texels): distance to the nearest pair's centre line. `plateOffsetMm` is
 * the acrylic plate's margin, 0 without a plate.
 */
export function computeLedWireFields(layout, compute, scale, cssPxPerMm, plateOffsetMm) {
    const createFarField = () => ({ width: compute.width, height: compute.height, data: new Float32Array(compute.width * compute.height).fill(1e4) });
    const fields = { jumpers: createFarField(), leads: createFarField() };
    const reach = LED_WIRE_RULES.fieldReachMm * cssPxPerMm * scale;
    const toTexel = (q) => ({ x: q.x * scale - compute.x - 0.5, y: q.y * scale - compute.y - 0.5 });
    for (const wire of listLedWires(layout, cssPxPerMm, plateOffsetMm)) {
        const pts = wire.points.map(toTexel), field = wire.kind === "lead" ? fields.leads : fields.jumpers;
        const minX = Math.min(...pts.map((q) => q.x)) - reach, maxX = Math.max(...pts.map((q) => q.x)) + reach;
        const minY = Math.min(...pts.map((q) => q.y)) - reach, maxY = Math.max(...pts.map((q) => q.y)) + reach;
        if (maxX < 0 || maxY < 0 || minX > compute.width || minY > compute.height)
            continue;
        const length = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) + Math.hypot(pts[2].x - pts[1].x, pts[2].y - pts[1].y) + Math.hypot(pts[3].x - pts[2].x, pts[3].y - pts[2].y);
        const steps = Math.max(4, Math.ceil(length / 3));
        let prev = pts[0];
        for (let s = 1; s <= steps; s++) {
            const next = evaluateCubic(pts, s / steps);
            stampWireSegment(field, prev, next, reach);
            prev = next;
        }
    }
    return fields;
}
