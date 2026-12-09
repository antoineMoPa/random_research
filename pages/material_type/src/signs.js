import { layoutText } from "./layout.js";
// ---------- Letterboard ----------
/** Letterboard proportions, in rail pitches (the pitch is the line height). From letterboard-mockup.html. */
export const LETTERBOARD = {
    /** Letter cap height over rail pitch: letters sit between two rails. */
    capPerPitch: 0.83,
    /** Rail height. */
    railBand: 0.075,
    /** Tile margin on each side of a glyph. */
    tilePad: 0.06,
    /** Flute panel past the outermost letters, left and right. */
    sideMargin: 0.45,
    /** Flute panel above the first rail and below the last one. */
    endMargin: 0.3,
    /** Aluminium frame around the panel. */
    frame: 0.12,
    /** How far its drop shadow reaches on the backdrop. */
    shadowReach: 0.35,
    /** Pitch of a real 8 in letterboard track (mm): sets the scale of grime, scratches and peel. */
    realPitchMm: 230,
};
/** Most tiles one rail row holds: the tile texture is this wide. */
export const MAX_TILES_PER_ROW = 255;
export const LETTERBOARD_COLORS = [
    { label: "Black", color: "#16171a" },
    { label: "Red", color: "#a3141a" },
    { label: "Blue", color: "#1b3f9e" },
];
const LETTER_COLOURS = {
    "#16171a": { albedo: [0.05, 0.05, 0.06], wall: [0.2, 0.21, 0.24], glow: [0.01, 0.01, 0.01] },
    "#a3141a": { albedo: [0.6, 0.06, 0.06], wall: [0.4, 0.07, 0.07], glow: [0.9, 0.09, 0.054] },
    "#1b3f9e": { albedo: [0.05, 0.12, 0.46], wall: [0.09, 0.14, 0.34], glow: [0.06, 0.22, 0.95] },
};
/** Parses #rrggbb into 0..1 channels. */
function parseHexChannels(hex) {
    const h = hex.replace("#", "");
    return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
}
/** The letter look for a swatch colour; a custom colour gets one derived from its hex. */
export function describeLetterColour(hex) {
    const known = LETTER_COLOURS[hex.toLowerCase()];
    if (known)
        return known;
    const c = parseHexChannels(hex).map((v) => v * v);
    return { albedo: c, wall: c.map((v) => 0.12 + 0.6 * v), glow: c.map((v) => Math.min(1, v * 1.3)) };
}
/** Lays a letterboard out: the line height is one rail pitch and each glyph gets room for its tile. */
export function layoutLetterboardText(req) {
    const pitch = req.capPx / LETTERBOARD.capPerPitch;
    const base = layoutText({ ...req, letterSpacingPx: 2 * LETTERBOARD.tilePad * pitch });
    const top = req.centerY - (base.lines.length * pitch) / 2;
    const lines = base.lines.map((l, i) => ({ ...l, baseline: Math.round(top + i * pitch + (pitch + req.capPx) / 2) }));
    return { ...base, lineHeight: pitch, lines };
}
const inkProbe = document.createElement("canvas").getContext("2d");
/** Left and right ink edges of each visible glyph of a line (CSS px), from the layout's pen positions. */
function measureGlyphInks(layout, line) {
    inkProbe.font = layout.font;
    inkProbe.letterSpacing = "0px";
    const out = [];
    const chars = [...line.text];
    let prefix = "";
    for (const ch of chars) {
        const pen = line.x + (prefix ? layout.measure(prefix) + layout.letterSpacingPx : 0);
        prefix += ch;
        if (!ch.trim())
            continue;
        const m = inkProbe.measureText(ch);
        out.push({ x0: pen - m.actualBoundingBoxLeft, x1: pen + Math.max(m.actualBoundingBoxRight, m.width * 0.3) });
    }
    return out;
}
/** Tiles of a line: each glyph's ink plus a margin, split halfway where neighbouring tiles would overlap. */
function measureLineTiles(layout, line, pad) {
    const inks = measureGlyphInks(layout, line);
    return inks.map((ink, i) => {
        const prev = inks[i - 1], next = inks[i + 1];
        const x0 = prev ? Math.max(ink.x0 - pad, (prev.x1 + ink.x0) / 2) : ink.x0 - pad;
        const x1 = next ? Math.min(ink.x1 + pad, (ink.x1 + next.x0) / 2) : ink.x1 + pad;
        return { x0, x1 };
    });
}
/** The letterboard a layout (from layoutLetterboardText) stands on. */
export function measureLetterboardGeometry(layout) {
    const pitch = layout.lineHeight, pad = LETTERBOARD.tilePad * pitch;
    const first = layout.lines[0];
    const rail0 = first.baseline - layout.capPx / 2 - pitch / 2;
    const rows = layout.lines.map((l) => measureLineTiles(layout, l, pad));
    let x0 = Infinity, x1 = -Infinity;
    for (const row of rows)
        for (const t of row) {
            x0 = Math.min(x0, t.x0);
            x1 = Math.max(x1, t.x1);
        }
    if (!Number.isFinite(x0)) {
        x0 = first.x - pitch;
        x1 = first.x + pitch;
    }
    const side = LETTERBOARD.sideMargin * pitch, end = LETTERBOARD.endMargin * pitch, frame = LETTERBOARD.frame * pitch;
    const face = { x0: x0 - side, y0: rail0 - end, x1: x1 + side, y1: rail0 + layout.lines.length * pitch + end };
    const slab = { x0: face.x0 - frame, y0: face.y0 - frame, x1: face.x1 + frame, y1: face.y1 + frame };
    return { face, slab, frame, pitch, rail0, rows, shadowReach: LETTERBOARD.shadowReach * pitch };
}
/**
 * Tile texture data (RGBA float, device px): one texel row per rail row. Texel 0 holds the row's tile count, texel
 * i ≥ 1 holds tile i - 1: its left and right edge and a 0..1 seed.
 */
export function packLetterboardTiles(geometry, dpr) {
    const width = Math.min(MAX_TILES_PER_ROW, Math.max(1, ...geometry.rows.map((r) => r.length))) + 1;
    const height = Math.max(1, geometry.rows.length);
    const data = new Float32Array(width * height * 4);
    geometry.rows.forEach((row, r) => {
        const tiles = row.slice(0, width - 1);
        data[r * width * 4] = tiles.length;
        tiles.forEach((t, i) => {
            const o = (r * width + i + 1) * 4;
            data[o] = t.x0 * dpr;
            data[o + 1] = t.x1 * dpr;
            data[o + 2] = ((r * 7919 + i * 104729) % 1000) / 1000;
        });
    });
    return { width, height, data };
}
// ---------- Departure board ----------
/** Departure board proportions, in pixel pitches. From dotmatrix-mockup.html. */
export const DEPARTURE = {
    /** Dark divider between character cells. */
    cellGap: 2.3,
    /** Bar between rows. */
    rowGap: 3.6,
    /** Matte board face around the cell table. */
    margin: 4.5,
    /** How far the board's drop shadow reaches on the backdrop. */
    shadowReach: 5,
};
export const DEPARTURE_COLORS = [
    { label: "Amber", color: "#ffe014" },
    { label: "Red", color: "#ff290d" },
    { label: "Green", color: "#73ff33" },
    { label: "White", color: "#ebf0e6" },
];
const DEPARTURE_HUES = {
    "#ffe014": [1.0, 0.88, 0.08],
    "#ff290d": [1.0, 0.16, 0.05],
    "#73ff33": [0.45, 1.0, 0.2],
    "#ebf0e6": [0.92, 0.94, 0.9],
};
/** The lit-pixel colour for a swatch, or the custom colour itself. */
export function describeDepartureHue(hex) {
    return DEPARTURE_HUES[hex.toLowerCase()] ?? parseHexChannels(hex);
}
/** 5×7 glyphs: five columns, bit 0 at the top. The classic HD44780-style font. */
const FONT_5X7 = {
    " ": [0, 0, 0, 0, 0], "!": [0, 0, 0x5f, 0, 0], '"': [0, 7, 0, 7, 0], "#": [0x14, 0x7f, 0x14, 0x7f, 0x14],
    $: [0x24, 0x2a, 0x7f, 0x2a, 0x12], "%": [0x23, 0x13, 8, 0x64, 0x62], "&": [0x36, 0x49, 0x55, 0x22, 0x50], "'": [0, 5, 3, 0, 0],
    "(": [0, 0x1c, 0x22, 0x41, 0], ")": [0, 0x41, 0x22, 0x1c, 0], "*": [8, 0x2a, 0x1c, 0x2a, 8], "+": [8, 8, 0x3e, 8, 8],
    ",": [0, 0x50, 0x30, 0, 0], "-": [8, 8, 8, 8, 8], ".": [0, 0x60, 0x60, 0, 0], "/": [0x20, 0x10, 8, 4, 2],
    "0": [0x3e, 0x41, 0x41, 0x41, 0x3e], "1": [0, 0x42, 0x7f, 0x40, 0], "2": [0x42, 0x61, 0x51, 0x49, 0x46], "3": [0x21, 0x41, 0x45, 0x4b, 0x31],
    "4": [0x18, 0x14, 0x12, 0x7f, 0x10], "5": [0x27, 0x45, 0x45, 0x45, 0x39], "6": [0x3c, 0x4a, 0x49, 0x49, 0x30], "7": [1, 0x71, 9, 5, 3],
    "8": [0x36, 0x49, 0x49, 0x49, 0x36], "9": [6, 0x49, 0x49, 0x29, 0x1e],
    ":": [0, 0x36, 0x36, 0, 0], ";": [0, 0x56, 0x36, 0, 0], "<": [0, 8, 0x14, 0x22, 0x41], "=": [0x14, 0x14, 0x14, 0x14, 0x14],
    ">": [0x41, 0x22, 0x14, 8, 0], "?": [2, 1, 0x51, 9, 6], "@": [0x32, 0x49, 0x79, 0x41, 0x3e],
    A: [0x7e, 0x11, 0x11, 0x11, 0x7e], B: [0x7f, 0x49, 0x49, 0x49, 0x36], C: [0x3e, 0x41, 0x41, 0x41, 0x22], D: [0x7f, 0x41, 0x41, 0x22, 0x1c],
    E: [0x7f, 0x49, 0x49, 0x49, 0x41], F: [0x7f, 9, 9, 9, 1], G: [0x3e, 0x41, 0x49, 0x49, 0x7a], H: [0x7f, 8, 8, 8, 0x7f],
    I: [0, 0x41, 0x7f, 0x41, 0], J: [0x20, 0x40, 0x41, 0x3f, 1], K: [0x7f, 8, 0x14, 0x22, 0x41], L: [0x7f, 0x40, 0x40, 0x40, 0x40],
    M: [0x7f, 2, 0x0c, 2, 0x7f], N: [0x7f, 4, 8, 0x10, 0x7f], O: [0x3e, 0x41, 0x41, 0x41, 0x3e], P: [0x7f, 9, 9, 9, 6],
    Q: [0x3e, 0x41, 0x51, 0x21, 0x5e], R: [0x7f, 9, 0x19, 0x29, 0x46], S: [0x46, 0x49, 0x49, 0x49, 0x31], T: [1, 1, 0x7f, 1, 1],
    U: [0x3f, 0x40, 0x40, 0x40, 0x3f], V: [0x1f, 0x20, 0x40, 0x20, 0x1f], W: [0x3f, 0x40, 0x38, 0x40, 0x3f], X: [0x63, 0x14, 8, 0x14, 0x63],
    Y: [7, 8, 0x70, 8, 7], Z: [0x61, 0x51, 0x49, 0x45, 0x43],
    "[": [0, 0x7f, 0x41, 0x41, 0], "]": [0, 0x41, 0x41, 0x7f, 0], _: [0x40, 0x40, 0x40, 0x40, 0x40], "€": [0x14, 0x3e, 0x55, 0x41, 0x22],
};
/** The 5×7 glyph a typed character shows: boards write in capitals, accents dropped; unknown characters show blank. */
export function findPixelGlyph(ch) {
    const plain = ch.normalize("NFD")[0]?.toUpperCase() ?? " ";
    return FONT_5X7[plain] ?? FONT_5X7[" "];
}
/** Character cells a request's width fits. */
function countFittingColumns(maxWidth, pitch) {
    return Math.max(4, Math.floor((maxWidth + DEPARTURE.cellGap * pitch) / ((5 + DEPARTURE.cellGap) * pitch)));
}
/** Splits a paragraph into [start, end) ranges of at most `columns` characters, breaking after spaces when it can. */
function wrapParagraphByColumns(text, offset, columns) {
    const out = [];
    let start = 0;
    while (text.length - start > columns) {
        const window = text.slice(start, start + columns + 1);
        const space = window.lastIndexOf(" ");
        const end = space > 0 ? start + space + 1 : start + columns;
        out.push([offset + start, offset + end]);
        start = end;
    }
    out.push([offset + start, offset + text.length]);
    return out;
}
/**
 * Lays a departure board out in its own monospaced grid: a cell is 5 pixels plus a divider, a row is 7 pixels plus a
 * bar, a pixel is a seventh of the letter height. Lines start at the grid's left edge; the grid is centred on the box.
 * The font of the request is ignored.
 */
export function layoutDepartureText(req) {
    const pitch = req.capPx / 7, stride = (5 + DEPARTURE.cellGap) * pitch, rowStride = (7 + DEPARTURE.rowGap) * pitch;
    const columns = countFittingColumns(req.maxWidth, pitch);
    const ranges = [];
    let offset = 0;
    for (const paragraph of req.text.split("\n")) {
        ranges.push(...wrapParagraphByColumns(paragraph, offset, columns));
        offset += paragraph.length + 1;
    }
    const cells = Math.max(1, ...ranges.map(([s, e]) => req.text.slice(s, e).trimEnd().length));
    const x = Math.round(req.centerX - (cells * stride - DEPARTURE.cellGap * pitch) / 2);
    const top = req.centerY - (ranges.length * rowStride) / 2;
    const lines = ranges.map(([start, end], i) => ({ start, end, text: req.text.slice(start, end), x, baseline: top + i * rowStride + (rowStride + req.capPx) / 2 }));
    const measure = (s) => (s ? s.length * stride - 0.5 * DEPARTURE.cellGap * pitch : 0);
    const measureInk = (s) => ({ left: 0, right: Math.max(0, s.length * stride - DEPARTURE.cellGap * pitch), ascent: req.capPx, descent: 0 });
    return { font: `departure ${req.capPx}px`, letterSpacingPx: 0, capPx: req.capPx, lineHeight: rowStride, lines, measure, measureInk };
}
/** The board a layout (from layoutDepartureText) is shown on. */
export function measureDepartureGeometry(layout) {
    const pitch = layout.capPx / 7, stride = (5 + DEPARTURE.cellGap) * pitch, rowStride = layout.lineHeight;
    const first = layout.lines[0];
    const columns = Math.max(1, ...layout.lines.map((l) => l.text.trimEnd().length));
    const rows = layout.lines.length;
    const originX = first.x, originY = first.baseline - layout.capPx;
    const half = 0.5 * DEPARTURE.rowGap * pitch;
    const table = { x0: originX - 0.55 * pitch, y0: originY - half, x1: originX + columns * stride - (DEPARTURE.cellGap - 0.55) * pitch, y1: originY + rows * rowStride - half };
    const m = DEPARTURE.margin * pitch;
    const slab = { x0: table.x0 - m, y0: table.y0 - m, x1: table.x1 + m, y1: table.y1 + m };
    return { originX, originY, pitch, columns, rows, table, slab, shadowReach: DEPARTURE.shadowReach * pitch };
}
/**
 * Lit pixels of the board (R8): each cell takes six texel columns, five for its glyph and a sixth set when the cell
 * shows a character (its window reads dark behind it); each row takes seven texel rows.
 */
export function packDeparturePixels(layout, geometry) {
    const width = geometry.columns * 6, height = geometry.rows * 7;
    const data = new Uint8Array(width * height);
    layout.lines.forEach((line, row) => {
        [...line.text].slice(0, geometry.columns).forEach((ch, cell) => {
            const glyph = findPixelGlyph(ch);
            let any = false;
            glyph.forEach((bits, gx) => {
                for (let gy = 0; gy < 7; gy++) {
                    if (!(bits & (1 << gy)))
                        continue;
                    data[(row * 7 + gy) * width + cell * 6 + gx] = 255;
                    any = true;
                }
            });
            if (any)
                for (let gy = 0; gy < 7; gy++)
                    data[(row * 7 + gy) * width + cell * 6 + 5] = 255;
        });
    });
    return { width, height, data };
}
// ---------- Both ----------
/** Lays a sign box out with its own rules. */
export function layoutSignText(kind, req) {
    return kind === "letterboard" ? layoutLetterboardText(req) : layoutDepartureText(req);
}
/** The slab a sign box draws (CSS px), and how far its shadow reaches past it. */
export function measureSignSlab(kind, layout) {
    const g = kind === "letterboard" ? measureLetterboardGeometry(layout) : measureDepartureGeometry(layout);
    return { slab: g.slab, shadowReach: g.shadowReach };
}
export function listSignColors(kind) {
    return kind === "letterboard" ? LETTERBOARD_COLORS : DEPARTURE_COLORS;
}
