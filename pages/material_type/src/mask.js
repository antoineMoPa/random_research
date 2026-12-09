/** Draws the layout's glyphs into a texel window (integer `region`, in pixels of `scale` per CSS px); alpha 0..1. */
export function drawLayoutCoverage(layout, region, scale) {
    const { width, height } = region;
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const g = canvas.getContext("2d", { willReadFrequently: true });
    g.setTransform(scale, 0, 0, scale, -region.x, -region.y);
    g.font = layout.font;
    g.letterSpacing = `${layout.letterSpacingPx}px`;
    g.fillStyle = "#fff";
    for (const l of layout.lines) {
        const top = (l.baseline - layout.capPx * 1.6) * scale, bottom = (l.baseline + layout.capPx) * scale;
        if (l.text.trim() && bottom >= region.y && top <= region.y + height)
            g.fillText(l.text, l.x, l.baseline);
    }
    const rgba = g.getImageData(0, 0, width, height).data;
    const data = new Float32Array(width * height);
    for (let i = 0; i < data.length; i++)
        data[i] = rgba[i * 4 + 3] / 255;
    return { width, height, data };
}
const INF = 1e20;
/** 1D squared distance transform (Felzenszwalb & Huttenlocher), in place over `f` with scratch buffers. */
function transformLineSquaredDistance(f, n, d, v, z) {
    let k = 0;
    v[0] = 0;
    z[0] = -INF;
    z[1] = INF;
    for (let q = 1; q < n; q++) {
        let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
        while (s <= z[k]) {
            k--;
            s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
        }
        k++;
        v[k] = q;
        z[k] = s;
        z[k + 1] = INF;
    }
    k = 0;
    for (let q = 0; q < n; q++) {
        while (z[k + 1] < q)
            k++;
        d[q] = (q - v[k]) * (q - v[k]) + f[v[k]];
    }
}
/** Euclidean distance from every pixel to the nearest pixel where `isSeed` is true. */
function measureDistanceToSeeds(width, height, isSeed) {
    const grid = new Float64Array(width * height);
    for (let i = 0; i < grid.length; i++)
        grid[i] = isSeed(i) ? 0 : INF;
    return measureDistanceFromSquaredSeeds(width, height, grid);
}
/**
 * Lower envelope of seeded paraboloids: sqrt(min over q of |p - q|^2 + grid[q]), with grid holding each seed's own
 * squared distance (0 for an exact seed, INF elsewhere). Overwrites `grid`.
 */
export function measureDistanceFromSquaredSeeds(width, height, grid) {
    const n = Math.max(width, height);
    const f = new Float64Array(n), d = new Float64Array(n), z = new Float64Array(n + 1);
    const v = new Int32Array(n);
    for (let x = 0; x < width; x++) {
        for (let y = 0; y < height; y++)
            f[y] = grid[y * width + x];
        transformLineSquaredDistance(f, height, d, v, z);
        for (let y = 0; y < height; y++)
            grid[y * width + x] = d[y];
    }
    const out = new Float32Array(width * height);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++)
            f[x] = grid[y * width + x];
        transformLineSquaredDistance(f, width, d, v, z);
        for (let x = 0; x < width; x++)
            out[y * width + x] = Math.sqrt(d[x]);
    }
    return out;
}
/** Signed distance to the coverage's 0.5 boundary, in pixels: positive inside, sub-pixel near the edge. */
export function computeSignedDistance(coverage) {
    const { width, height, data } = coverage;
    const toInside = measureDistanceToSeeds(width, height, (i) => data[i] >= 0.5);
    const toOutside = measureDistanceToSeeds(width, height, (i) => data[i] < 0.5);
    const out = new Float32Array(width * height);
    for (let i = 0; i < out.length; i++) {
        const a = data[i];
        const s = a >= 0.5 ? toOutside[i] - 0.5 : 0.5 - toInside[i];
        out[i] = Math.abs(s) < 1 ? a - 0.5 : s;
    }
    return { width, height, data: out };
}
/** Box-blurs a field `passes` times with radius `r` (three passes ≈ gaussian). */
export function blurField(field, r, passes = 3) {
    const { width, height } = field;
    let src = Float32Array.from(field.data);
    let tmp = new Float32Array(src.length);
    const radius = Math.max(1, Math.round(r));
    const norm = 1 / (2 * radius + 1);
    for (let p = 0; p < passes; p++) {
        for (let y = 0; y < height; y++) {
            const row = y * width;
            let acc = 0;
            for (let x = -radius; x <= radius; x++)
                acc += src[row + Math.min(width - 1, Math.max(0, x))];
            for (let x = 0; x < width; x++) {
                tmp[row + x] = acc * norm;
                acc += src[row + Math.min(width - 1, x + radius + 1)] - src[row + Math.max(0, x - radius)];
            }
        }
        for (let x = 0; x < width; x++) {
            let acc = 0;
            for (let y = -radius; y <= radius; y++)
                acc += tmp[Math.min(height - 1, Math.max(0, y)) * width + x];
            for (let y = 0; y < height; y++) {
                src[y * width + x] = acc * norm;
                acc += tmp[Math.min(height - 1, y + radius + 1) * width + x] - tmp[Math.max(0, y - radius) * width + x];
            }
        }
    }
    tmp = src;
    return { width, height, data: tmp };
}
/**
 * Smooths a distance field with a 5-tap binomial blur (port of the neon mockup's blurDistanceField): it removes the
 * 1 px radial streaks an EDT seeded from anti-aliased coverage leaves and keeps a linear ramp unchanged.
 */
export function blurDistanceField(field) {
    const { width: w, height: h, data } = field;
    const tmp = new Float32Array(w * h), out = new Float32Array(w * h), k = [1, 4, 6, 4, 1];
    for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++) {
            let acc = 0;
            for (let j = -2; j <= 2; j++)
                acc += k[j + 2] * data[y * w + Math.min(w - 1, Math.max(0, x + j))];
            tmp[y * w + x] = acc / 16;
        }
    for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++) {
            let acc = 0;
            for (let j = -2; j <= 2; j++)
                acc += k[j + 2] * tmp[Math.min(h - 1, Math.max(0, y + j)) * w + x];
            out[y * w + x] = acc / 16;
        }
    return { width: w, height: h, data: out };
}
/**
 * Distance (pixels) to the glyphs' skeleton, the centre line a neon tube follows (port of the neon mockup's
 * computeSkeletonDistanceField): an EDT seeded with the inside ridge pixels of the SDF, where its central-difference
 * gradient nearly vanishes. Corner spurs (bisectors of corners up to 90 deg, gradient >= 0.66) stay out.
 */
export function computeSkeletonDistanceField(sdf) {
    const { width: w, height: h, data } = sdf;
    const ridge = new Uint8Array(w * h);
    for (let y = 1; y < h - 1; y++)
        for (let x = 1; x < w - 1; x++) {
            const i = y * w + x;
            if (data[i] <= 0.5)
                continue;
            const gx = (data[i + 1] - data[i - 1]) / 2, gy = (data[i + w] - data[i - w]) / 2;
            if (gx * gx + gy * gy < 0.66 * 0.66)
                ridge[i] = 1;
        }
    return { width: w, height: h, data: measureDistanceToSeeds(w, h, (i) => ridge[i] === 1) };
}
