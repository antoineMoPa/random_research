// Lays a text box out (CSS px): each line centred on the box's centre, the block centred vertically on it, word wrap, and
// caret / hit-test geometry. Lines are centred one by one, so an edit only moves its own line.
const probe = document.createElement("canvas").getContext("2d");
/** Font size whose capital H is `capPx` tall. */
function measureFontSizeForCap(family, weight, capPx) {
    probe.font = `${weight} 100px "${family}"`;
    probe.letterSpacing = "0px";
    return capPx / Math.max(0.3, probe.measureText("H").actualBoundingBoxAscent / 100);
}
/** Splits one paragraph into wrapped [start, end) ranges, breaking after spaces, or inside words too long to fit. */
function wrapParagraph(text, offset, maxWidth, measure) {
    const out = [];
    let lineStart = 0, i = 0;
    while (i < text.length) {
        let wordEnd = i;
        while (wordEnd < text.length && text[wordEnd] !== " ")
            wordEnd++;
        while (wordEnd < text.length && text[wordEnd] === " ")
            wordEnd++;
        const candidate = text.slice(lineStart, wordEnd).trimEnd();
        if (measure(candidate) > maxWidth && i > lineStart) {
            out.push([offset + lineStart, offset + i]);
            lineStart = i;
            continue;
        }
        if (measure(candidate) > maxWidth) {
            let cut = i + 1;
            while (cut < wordEnd && measure(text.slice(lineStart, cut + 1)) <= maxWidth)
                cut++;
            out.push([offset + lineStart, offset + cut]);
            lineStart = i = cut;
            continue;
        }
        i = wordEnd;
    }
    out.push([offset + lineStart, offset + text.length]);
    return out;
}
export function layoutText(req) {
    const size = measureFontSizeForCap(req.family, req.weight, req.capPx);
    const font = `${req.weight} ${size}px "${req.family}"`;
    probe.font = font;
    probe.letterSpacing = `${req.letterSpacingPx}px`;
    const cache = new Map();
    const measure = (s) => {
        let w = cache.get(s);
        if (w === undefined) {
            w = s ? probe.measureText(s).width - req.letterSpacingPx : 0;
            cache.set(s, w);
        }
        return w;
    };
    const ranges = [];
    let offset = 0;
    for (const paragraph of req.text.split("\n")) {
        ranges.push(...wrapParagraph(paragraph, offset, req.maxWidth, measure));
        offset += paragraph.length + 1;
    }
    const lineHeight = req.capPx * 1.75;
    const top = req.centerY - (ranges.length * lineHeight) / 2;
    const lines = ranges.map(([start, end], i) => {
        const text = req.text.slice(start, end);
        return { start, end, text, x: Math.round(req.centerX - measure(text.trimEnd()) / 2), baseline: Math.round(top + i * lineHeight + (lineHeight + req.capPx) / 2) };
    });
    const measureInk = (s) => {
        probe.font = font;
        probe.letterSpacing = `${req.letterSpacingPx}px`;
        const m = probe.measureText(s);
        return { left: m.actualBoundingBoxLeft, right: m.actualBoundingBoxRight, ascent: m.actualBoundingBoxAscent, descent: m.actualBoundingBoxDescent };
    };
    return { font, letterSpacingPx: req.letterSpacingPx, capPx: req.capPx, lineHeight, lines, measure, measureInk };
}
/** The line a caret at `index` sits on: the last line starting at or before it (a soft wrap belongs to the next line). */
export function findLineOfIndex(layout, index) {
    let found = 0;
    layout.lines.forEach((l, i) => { if (l.start <= index)
        found = i; });
    return found;
}
export function measureCaretPosition(layout, index) {
    const line = findLineOfIndex(layout, index), l = layout.lines[line];
    const i = Math.min(index, l.end) - l.start;
    return { x: l.x + layout.measure(l.text.slice(0, i)), baseline: l.baseline, line };
}
/** Index nearest to x on a given line. */
export function findIndexOnLineAt(layout, line, x) {
    const l = layout.lines[Math.max(0, Math.min(layout.lines.length - 1, line))];
    const visibleEnd = l.start + l.text.trimEnd().length;
    const lastIndex = line < layout.lines.length - 1 && layout.lines[line + 1].start === l.end ? Math.max(l.start, visibleEnd) : l.end;
    let best = l.start, bestDist = Infinity;
    for (let i = l.start; i <= lastIndex; i++) {
        const d = Math.abs(l.x + layout.measure(l.text.slice(0, i - l.start)) - x);
        if (d < bestDist) {
            bestDist = d;
            best = i;
        }
    }
    return best;
}
/** Text index under a point (CSS px). */
export function hitTestLayout(layout, x, y) {
    const first = layout.lines[0];
    const topOfFirst = first.baseline - (layout.lineHeight + layout.capPx) / 2;
    const line = Math.floor((y - topOfFirst) / layout.lineHeight);
    return findIndexOnLineAt(layout, line, x);
}
