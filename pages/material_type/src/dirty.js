export function growRect(r, by) {
    return { x0: r.x0 - by, y0: r.y0 - by, x1: r.x1 + by, y1: r.y1 + by };
}
export function uniteRects(a, b) {
    return a ? { x0: Math.min(a.x0, b.x0), y0: Math.min(a.y0, b.y0), x1: Math.max(a.x1, b.x1), y1: Math.max(a.y1, b.y1) } : b;
}
export function clipRect(r, width, height) {
    const c = { x0: Math.max(0, r.x0), y0: Math.max(0, r.y0), x1: Math.min(width, r.x1), y1: Math.min(height, r.y1) };
    return c.x1 > c.x0 && c.y1 > c.y0 ? c : null;
}
function countCommonPrefix(a, b) {
    let i = 0;
    while (i < a.length && i < b.length && a[i] === b[i])
        i++;
    return i;
}
/** Ink box of a line from character `from` on (CSS px): measured left/right, room for accents and descenders. */
export function measureLineInkFrom(layout, line, from) {
    const cap = layout.capPx, start = line.x + layout.measure(line.text.slice(0, from));
    const ink = layout.measureInk(line.text.slice(from) || " ");
    return {
        x0: Math.min(start, start - ink.left) - 2,
        y0: line.baseline - cap * 1.5,
        x1: Math.max(start + layout.measure(line.text.slice(from)), start + ink.right) + 2,
        y1: line.baseline + cap * 0.75,
    };
}
/**
 * Glyphs before an edit that are redrawn with it: a new glyph's outset can merge with its neighbour's (touching
 * serifs, kerning). Script fonts join a whole word into one piece, so its shading may get re-laid from this
 * point on: a small, accepted seam risk in exchange for not redrawing whole words.
 */
const GLYPHS_BEFORE_EDIT = 2;
/** The CSS-px area whose pixels change between two layouts, or null if nothing visible changed. */
export function findChangedArea(before, after) {
    if (!before || before.font !== after.font || before.capPx !== after.capPx)
        return { x0: -Infinity, y0: -Infinity, x1: Infinity, y1: Infinity };
    let dirty = null;
    for (let i = 0; i < Math.max(before.lines.length, after.lines.length); i++) {
        const a = before.lines[i], b = after.lines[i];
        if (a && b && a.text === b.text && a.x === b.x && a.baseline === b.baseline)
            continue;
        const sameSpot = a && b && a.x === b.x && a.baseline === b.baseline;
        const prefix = sameSpot ? countCommonPrefix(a.text, b.text) : 0;
        const from = (s) => Math.max(0, Math.min(prefix, s.length) - GLYPHS_BEFORE_EDIT);
        if (a)
            dirty = uniteRects(dirty, measureLineInkFrom(before, a, from(a.text)));
        if (b)
            dirty = uniteRects(dirty, measureLineInkFrom(after, b, from(b.text)));
    }
    return dirty;
}
/** Ink box of a whole layout (CSS px); an empty text gets a caret-sized box. */
export function measureLayoutInk(layout) {
    let ink = null;
    for (const line of layout.lines)
        if (line.text.trim())
            ink = uniteRects(ink, measureLineInkFrom(layout, line, 0));
    if (ink)
        return ink;
    const first = layout.lines[0];
    return { x0: first.x - layout.capPx * 0.4, y0: first.baseline - layout.capPx * 1.5, x1: first.x + layout.capPx * 0.4, y1: first.baseline + layout.capPx * 0.75 };
}
/** Tight box around a layout's letters (CSS px): cap height up, descenders down. For the selection frame and hit tests. */
export function measureLayoutLetters(layout) {
    let r = null;
    for (const line of layout.lines) {
        const ink = layout.measureInk(line.text || " ");
        const w = layout.measure(line.text.trimEnd());
        // The line's real ink, vertically too: no room kept for descenders a line does not have. An empty line keeps a
        // cap height, so the caret's box never collapses.
        const ascent = line.text.trim() ? ink.ascent : layout.capPx, descent = line.text.trim() ? Math.max(0, ink.descent) : 0;
        r = uniteRects(r, { x0: line.x - Math.max(0, ink.left), y0: line.baseline - ascent, x1: Math.max(line.x + w, line.x + ink.right), y1: line.baseline + descent });
    }
    return r;
}
