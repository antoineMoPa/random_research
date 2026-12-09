// The tube path: the pruned skeleton as a graph of nodes (free ends, junctions) and chains between them, each chain
// a smooth polyline with its corners rounded to a minimum bend radius (the curvature clamp). Glass neon and LED flex
// follow it (skeleton.ts). The graph keeps node ids and degrees so later rules (stroke simplification, run planning
// with painted jumpers) can walk it: a path cover pairs odd-degree nodes and chains are its edges.
/** Moving-average radius (skeleton px) and passes that turn the pixel staircase into a smooth curve. */
const SMOOTH_RADIUS = 3;
const SMOOTH_PASSES = 2;
/** Gaussian widths, in bend radii, tried in turn until no corner is tighter than the radius. */
const CLAMP_SIGMAS = [0.35, 0.7];
/** A corner needs rounding when its curvature exceeds this many times 1 / radius. */
const CLAMP_TOLERANCE = 1.25;
/** Point spacing (grid px) the clamp works at. */
const RESAMPLE_PX = 1.5;
/** Windows that turn more than this (radians) are loops, not corners: smoothing would collapse them. */
const LOOP_TURN = 0.65 * Math.PI;
/** No point moves farther than this many bend radii (a 90 degree fillet moves the corner about 0.41 of one). */
const MAX_SHIFT_RADII = 0.45;
function listNeighbourOffsets(w) {
    return Int32Array.from([-w, -w + 1, 1, w + 1, w, w - 1, -1, -w - 1]);
}
function countMaskNeighbours(mask, i, nb) {
    let n = 0;
    for (let k = 0; k < 8; k++)
        n += mask[i + nb[k]];
    return n;
}
/** Splits a 1 px skeleton into nodes and the chains between them (closed loops without nodes included). */
export function traceTubeGraph(mask, w, h) {
    const nb = listNeighbourOffsets(w);
    const degree = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++)
        if (mask[i])
            degree[i] = countMaskNeighbours(mask, i, nb);
    const isNode = (i) => degree[i] !== 2;
    const nodeIds = new Map();
    const nodes = [];
    const findNodeId = (i) => {
        if (!isNode(i))
            return -1;
        let id = nodeIds.get(i);
        if (id === undefined) {
            id = nodes.length;
            nodeIds.set(i, id);
            nodes.push({ x: (i % w) + 0.5, y: Math.floor(i / w) + 0.5, degree: degree[i] });
        }
        return id;
    };
    const used = new Uint8Array(w * h);
    const pixelChains = [];
    const walkChain = (from, first) => {
        const chain = [from, first];
        let prev = from, cur = first;
        while (!isNode(cur) && !used[cur]) {
            used[cur] = 1;
            let next = -1;
            for (let k = 0; k < 8; k++) {
                const j = cur + nb[k];
                if (mask[j] && j !== prev && (!used[j] || isNode(j))) {
                    next = j;
                    break;
                }
            }
            if (next < 0)
                break;
            chain.push(next);
            prev = cur;
            cur = next;
            if (cur === from)
                break;
        }
        return chain;
    };
    for (let i = 0; i < w * h; i++) {
        if (!mask[i] || !isNode(i))
            continue;
        if (degree[i] === 0) {
            pixelChains.push({ chain: [i], closed: false });
            continue;
        }
        for (let k = 0; k < 8; k++) {
            const j = i + nb[k];
            if (!mask[j] || (used[j] && !isNode(j)))
                continue;
            if (isNode(j)) {
                if (j > i)
                    pixelChains.push({ chain: [i, j], closed: false });
                continue;
            }
            pixelChains.push({ chain: walkChain(i, j), closed: false });
        }
    }
    // Loops without any node (an O): start anywhere.
    for (let i = 0; i < w * h; i++) {
        if (!mask[i] || used[i] || isNode(i))
            continue;
        used[i] = 1;
        let first = -1;
        for (let k = 0; k < 8; k++)
            if (mask[i + nb[k]]) {
                first = i + nb[k];
                break;
            }
        if (first < 0)
            continue;
        const chain = walkChain(i, first);
        if (chain[chain.length - 1] === i)
            chain.pop();
        pixelChains.push({ chain, closed: true });
    }
    const chains = pixelChains.map(({ chain, closed }) => ({
        xs: Float64Array.from(chain, (i) => (i % w) + 0.5),
        ys: Float64Array.from(chain, (i) => Math.floor(i / w) + 0.5),
        closed,
        startNode: closed ? -1 : findNodeId(chain[0]),
        endNode: closed ? -1 : findNodeId(chain[chain.length - 1]),
    }));
    return { nodes, chains };
}
/** Moving-average smoothing of a chain's pixel centres; open chains keep their end points (junctions stay shared). */
export function smoothChainStaircase(chain) {
    const { xs, ys, closed } = chain;
    const n = xs.length;
    if (n < 3)
        return;
    for (let pass = 0; pass < SMOOTH_PASSES; pass++) {
        const sx = Float64Array.from(xs), sy = Float64Array.from(ys);
        for (let i = closed ? 0 : 1; i < (closed ? n : n - 1); i++) {
            const r = closed ? Math.min(SMOOTH_RADIUS, Math.floor((n - 1) / 2)) : Math.min(SMOOTH_RADIUS, i, n - 1 - i);
            let ax = 0, ay = 0;
            for (let j = -r; j <= r; j++) {
                const k = (i + j + n) % n;
                ax += sx[k];
                ay += sy[k];
            }
            xs[i] = ax / (2 * r + 1);
            ys[i] = ay / (2 * r + 1);
        }
    }
}
/** The chain's points again, `ds` apart along it (open chains keep both end points exactly). */
function resampleChainEvenly(xs, ys, closed, ds) {
    const n = xs.length, segs = closed ? n : n - 1;
    let total = 0;
    for (let i = 0; i < segs; i++)
        total += Math.hypot(xs[(i + 1) % n] - xs[i], ys[(i + 1) % n] - ys[i]);
    const count = Math.max(2, Math.round(total / ds) + (closed ? 0 : 1));
    const step = total / (closed ? count : count - 1);
    const ox = new Float64Array(count), oy = new Float64Array(count);
    let seg = 0, segStart = 0, segLen = segs > 0 ? Math.hypot(xs[1 % n] - xs[0], ys[1 % n] - ys[0]) : 0;
    for (let k = 0; k < count; k++) {
        const s = k * step;
        while (seg < segs - 1 && s > segStart + segLen) {
            segStart += segLen;
            seg++;
            segLen = Math.hypot(xs[(seg + 1) % n] - xs[seg], ys[(seg + 1) % n] - ys[seg]);
        }
        const t = segLen > 0 ? Math.min(1, Math.max(0, (s - segStart) / segLen)) : 0;
        ox[k] = xs[seg] + (xs[(seg + 1) % n] - xs[seg]) * t;
        oy[k] = ys[seg] + (ys[(seg + 1) % n] - ys[seg]) * t;
    }
    if (!closed) {
        ox[count - 1] = xs[n - 1];
        oy[count - 1] = ys[n - 1];
    }
    return { xs: ox, ys: oy };
}
/** A chain value at any index: wrapped for loops, point-reflected past open ends (so a line stays a line). */
function readExtendedValue(v, i, closed) {
    const n = v.length;
    if (closed)
        return v[((i % n) + n) % n];
    if (i < 0)
        return 2 * v[0] - v[Math.min(-i, n - 1)];
    if (i > n - 1)
        return 2 * v[n - 1] - v[Math.max(2 * (n - 1) - i, 0)];
    return v[i];
}
/** Three box passes of radius r (about a gaussian of sigma r) along a chain coordinate. */
function blurChainCoordinate(v, closed, r) {
    let cur = v;
    const n = v.length, norm = 1 / (2 * r + 1);
    for (let pass = 0; pass < 3; pass++) {
        const out = new Float64Array(n);
        let acc = 0;
        for (let j = -r; j <= r; j++)
            acc += readExtendedValue(cur, j, closed);
        for (let i = 0; i < n; i++) {
            out[i] = acc * norm;
            acc += readExtendedValue(cur, i + r + 1, closed) - readExtendedValue(cur, i - r, closed);
        }
        cur = out;
    }
    return cur;
}
/** Signed turn (radians) between the segment into each point and the one out of it; 0 at open ends. */
function measurePointTurns(xs, ys, closed) {
    const n = xs.length, turns = new Float64Array(n);
    for (let i = 0; i < n; i++) {
        if (!closed && (i === 0 || i === n - 1))
            continue;
        const a = (i - 1 + n) % n, b = (i + 1) % n;
        const t = Math.atan2(ys[b] - ys[i], xs[b] - xs[i]) - Math.atan2(ys[i] - ys[a], xs[i] - xs[a]);
        turns[i] = t - 2 * Math.PI * Math.round(t / (2 * Math.PI));
    }
    return turns;
}
/** Curvature (1 / px) at each point, from the turn over ±h points (h ≥ 2 so pixel noise averages out). */
export function measureChainCurvature(xs, ys, closed, h, turns = measurePointTurns(xs, ys, closed)) {
    const n = xs.length, out = new Float64Array(n);
    const prefix = new Float64Array(n + 1);
    for (let i = 0; i < n; i++)
        prefix[i + 1] = prefix[i] + turns[i];
    for (let i = 0; i < n; i++) {
        let sum = 0, length = 0;
        if (closed && n > 2 * h + 1) {
            for (let j = -h; j <= h; j++)
                sum += turns[(i + j + n) % n];
            length = 2 * h + 1;
        }
        else {
            const a = Math.max(0, i - h), b = Math.min(n - 1, i + h);
            sum = prefix[b + 1] - prefix[a];
            length = b - a + 1;
        }
        out[i] = Math.abs(sum) / Math.max(1, length);
    }
    return out;
}
/** Total turn of the window ±w points around each point (for telling loops from corners). */
function measureWindowTurns(turns, closed, w) {
    const n = turns.length, out = new Float64Array(n);
    const prefix = new Float64Array(3 * n + 1);
    for (let i = 0; i < 3 * n; i++)
        prefix[i + 1] = prefix[i] + turns[i % n];
    const wraps = closed && 2 * w + 1 < n;
    for (let i = 0; i < n; i++) {
        const a = wraps ? i - w + n : Math.max(0, i - w), b = wraps ? i + w + n : Math.min(n - 1, i + w);
        out[i] = Math.abs(prefix[b + 1] - prefix[a]);
    }
    return out;
}
/** A box sum of radius r over a chain array (wrapped for loops, clamped at open ends), via prefix sums. */
function sumChainWindow(v, closed, r) {
    const n = v.length, out = new Float64Array(n);
    const prefix = new Float64Array(3 * n + 1);
    for (let i = 0; i < 3 * n; i++)
        prefix[i + 1] = prefix[i] + v[i % n];
    const wraps = closed && 2 * r + 1 < n;
    for (let i = 0; i < n; i++) {
        const a = wraps ? i - r + n : Math.max(0, i - r) + n, b = wraps ? i + r + n : Math.min(n - 1, i + r) + n;
        out[i] = prefix[b + 1] - prefix[a];
    }
    return out;
}
/** 1 where any flag lies within ±r points, softened by a box blur of radius r. */
function spreadChainWeights(flags, closed, r) {
    const n = flags.length;
    const counts = sumChainWindow(Float64Array.from(flags), closed, r);
    const dilated = Float64Array.from(counts, (c) => (c > 0 ? 1 : 0));
    const sums = sumChainWindow(dilated, closed, r);
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++)
        out[i] = Math.min(1, sums[i] / (2 * r + 1));
    return out;
}
/**
 * Curvature clamp: rounds every corner of the chain to a centre-line radius of at least `radiusPx` (grid px). Tight
 * spots are blended toward a gaussian-smoothed copy, wider each round, until none is tighter than the radius; open
 * ends stay put (junctions stay joined). Loops, arches and hairpins (windows turning past ~120 degrees) and closed
 * counters too small for the radius keep their shape, and no point moves more than about a fillet's corner shift, so
 * script letters stay legible where the font is tighter than glass can bend.
 */
export function clampChainCurvature(chain, radiusPx) {
    if (chain.xs.length < 4 || radiusPx < 1.5)
        return;
    // Resampled about 1.5 grid px apart: still under half a texel, so the centre line stays dense enough to seed.
    let { xs, ys } = resampleChainEvenly(chain.xs, chain.ys, chain.closed, RESAMPLE_PX);
    const n = xs.length;
    if (chain.closed && n * RESAMPLE_PX < 2 * Math.PI * radiusPx * 1.2) {
        chain.xs = xs;
        chain.ys = ys;
        return;
    }
    // Lengths below are in points: the radius in point steps.
    const radiusPts = radiusPx / RESAMPLE_PX;
    const h = Math.max(2, Math.round(0.15 * radiusPts));
    for (const sigmaR of CLAMP_SIGMAS) {
        const sigma = Math.max(1, Math.round(sigmaR * radiusPts));
        // A stroke too short for this width would be dragged off its glyph: keep the rounding it already has.
        if (!chain.closed && 5 * sigma > n)
            break;
        const turns = measurePointTurns(xs, ys, chain.closed);
        const curvature = measureChainCurvature(xs, ys, chain.closed, h, turns);
        const windowTurn = measureWindowTurns(turns, chain.closed, Math.round(1.5 * sigma));
        const flags = new Uint8Array(n);
        let any = false;
        for (let i = 0; i < n; i++) {
            if (curvature[i] * radiusPts > CLAMP_TOLERANCE && windowTurn[i] < LOOP_TURN) {
                flags[i] = 1;
                any = true;
            }
        }
        if (!any)
            break;
        const weights = spreadChainWeights(flags, chain.closed, sigma);
        const bx = blurChainCoordinate(xs, chain.closed, sigma), by = blurChainCoordinate(ys, chain.closed, sigma);
        const nx = new Float64Array(n), ny = new Float64Array(n);
        for (let i = 0; i < n; i++) {
            const t = weights[i];
            let dx = (bx[i] - xs[i]) * t, dy = (by[i] - ys[i]) * t;
            const shift = Math.hypot(dx, dy), limit = MAX_SHIFT_RADII * radiusPx;
            if (shift > limit) {
                dx *= limit / shift;
                dy *= limit / shift;
            }
            nx[i] = xs[i] + dx;
            ny[i] = ys[i] + dy;
        }
        if (!chain.closed) {
            nx[0] = xs[0];
            ny[0] = ys[0];
            nx[n - 1] = xs[n - 1];
            ny[n - 1] = ys[n - 1];
        }
        xs = nx;
        ys = ny;
    }
    chain.xs = xs;
    chain.ys = ys;
}
/** Arc length (same units as the points) from the chain's first point to each point. */
export function measureChainArcLengths(xs, ys) {
    const n = xs.length, s = new Float64Array(n);
    for (let i = 1; i < n; i++)
        s[i] = s[i - 1] + Math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]);
    return s;
}
