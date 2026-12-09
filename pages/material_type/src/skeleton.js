import { GLASS_NEON_RULES } from "./light.js";
import { blurDistanceField, drawLayoutCoverage, measureDistanceFromSquaredSeeds } from "./mask.js";
import { computeClipField, computeElectrodeField, describePlacedChain, indexStrokePoints, joinTouchingFreeEnds, measureElectrodeAlong, placeSupportClips } from "./neon-fixtures.js";
import { planTubeRuns, weldButtEnds } from "./run-planning.js";
import { clampChainCurvature, smoothChainStaircase, traceTubeGraph } from "./tube-path.js";
/** An end branch is a spur (a corner bisector, serif, nub) when its discs reach less than this fraction of the junction's half width past the junction's disc. */
const SPUR_DISC_EXCESS = 0.45;
/** End branches shorter than this (device px) always go. */
const MIN_SPUR_PX = 3;
/** Components smaller than this (px) in a stroke thinner than MIN_COMPONENT_HALF_WIDTH_PX are specks. */
const MIN_COMPONENT_PX = 4;
const MIN_COMPONENT_HALF_WIDTH_PX = 2;
/** Texels around each centre-line point that get its exact distance before propagation fills the rest. */
const NEAR_TEXELS = 3;
/** The thinning grid is capped at this many pixels (huge boxes thin at a coarser grid). */
const MAX_THIN_PIXELS = 12_000_000;
const FAR = 1e4;
/** 8 neighbours in Zhang-Suen order: N, NE, E, SE, S, SW, W, NW (offsets filled per grid width). */
function listNeighbourOffsets(w) {
    return Int32Array.from([-w, -w + 1, 1, w + 1, w, w - 1, -1, -w - 1]);
}
/** Zhang-Suen thinning in place (1 = inside), visiting only the shrinking border instead of the whole grid. */
function thinMaskToSkeleton(mask, w, h) {
    const nb = listNeighbourOffsets(w);
    const stamp = new Int32Array(w * h);
    let round = 1;
    let candidates = [];
    for (let y = 1; y < h - 1; y++)
        for (let x = 1; x < w - 1; x++) {
            const i = y * w + x;
            if (!mask[i])
                continue;
            for (let k = 0; k < 8; k += 2)
                if (!mask[i + nb[k]]) {
                    candidates.push(i);
                    break;
                }
        }
    const remove = [];
    let quietSteps = 0;
    for (let step = 0; quietSteps < 2; step++) {
        const odd = step % 2 === 1;
        remove.length = 0;
        for (const i of candidates) {
            if (!mask[i])
                continue;
            const p2 = mask[i + nb[0]], p3 = mask[i + nb[1]], p4 = mask[i + nb[2]], p5 = mask[i + nb[3]];
            const p6 = mask[i + nb[4]], p7 = mask[i + nb[5]], p8 = mask[i + nb[6]], p9 = mask[i + nb[7]];
            const b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
            if (b < 2 || b > 6)
                continue;
            const a = (+(!p2 && !!p3)) + (+(!p3 && !!p4)) + (+(!p4 && !!p5)) + (+(!p5 && !!p6)) + (+(!p6 && !!p7)) + (+(!p7 && !!p8)) + (+(!p8 && !!p9)) + (+(!p9 && !!p2));
            if (a !== 1)
                continue;
            if (!odd ? p2 * p4 * p6 === 0 && p4 * p6 * p8 === 0 : p2 * p4 * p8 === 0 && p2 * p6 * p8 === 0)
                remove.push(i);
        }
        for (const i of remove)
            mask[i] = 0;
        quietSteps = remove.length ? 0 : quietSteps + 1;
        // Next candidates: the survivors (the other sub-iteration may take them) and the neighbours of removed pixels.
        round++;
        const next = [];
        for (const i of candidates)
            if (mask[i] && stamp[i] !== round) {
                stamp[i] = round;
                next.push(i);
            }
        for (const i of remove)
            for (let k = 0; k < 8; k++) {
                const j = i + nb[k];
                if (mask[j] && stamp[j] !== round) {
                    stamp[j] = round;
                    next.push(j);
                }
            }
        candidates = next;
    }
}
function countSkeletonNeighbours(mask, i, nb) {
    let n = 0;
    for (let k = 0; k < 8; k++)
        n += mask[i + nb[k]];
    return n;
}
/**
 * Removes the staircase corners thinning leaves (a pixel with two orthogonal neighbours whose removal keeps the
 * curve connected), so every curve pixel has exactly two neighbours and only true junctions have three or more.
 */
function removeStaircaseCorners(mask, w, h) {
    const nb = listNeighbourOffsets(w);
    for (let y = 1; y < h - 1; y++)
        for (let x = 1; x < w - 1; x++) {
            const i = y * w + x;
            if (!mask[i])
                continue;
            const n = mask[i + nb[0]], e = mask[i + nb[2]], s = mask[i + nb[4]], west = mask[i + nb[6]];
            if (!((n && e) || (e && s) || (s && west) || (west && n)))
                continue;
            // Yokoi's 8-connectivity number over the ring E, NE, N, NW, W, SW, S, SE: 1 means removing i keeps connectivity.
            const ring = [e, mask[i + nb[1]], n, mask[i + nb[7]], west, mask[i + nb[5]], s, mask[i + nb[3]]];
            let c = 0;
            for (let k = 0; k < 8; k += 2) {
                const a = 1 - ring[k], b = 1 - ring[(k + 1) % 8], d = 1 - ring[(k + 2) % 8];
                c += a - a * b * d;
            }
            if (c === 1)
                mask[i] = 0;
        }
}
/** Walks from an end pixel to the first junction; returns the branch (end first) and whether a junction ends it. */
function traceEndBranch(grid, start, nb) {
    const { mask, w } = grid;
    const path = [start];
    let prev = -1, cur = start, length = 0;
    for (;;) {
        let next = -1;
        for (let k = 0; k < 8; k++) {
            const j = cur + nb[k];
            if (mask[j] && j !== prev) {
                next = j;
                break;
            }
        }
        if (next < 0)
            return { path, length, junction: -1 };
        const dx = (next % w) - (cur % w), dy = Math.floor(next / w) - Math.floor(cur / w);
        if (countSkeletonNeighbours(mask, next, nb) >= 3)
            return { path, length: length + Math.hypot(dx, dy), junction: next };
        length += Math.hypot(dx, dy);
        prev = cur;
        cur = next;
        path.push(cur);
        if (path.length > grid.w + grid.h)
            return { path, length, junction: -1 };
    }
}
/** Repeatedly drops end branches shorter than about the stroke half width at their junction (corner and serif spurs). */
function pruneSkeletonSpurs(grid, minSpurPx) {
    const { mask, w, h } = grid;
    const nb = listNeighbourOffsets(w);
    for (let round = 0; round < 3; round++) {
        const ends = [];
        for (let y = 1; y < h - 1; y++)
            for (let x = 1; x < w - 1; x++) {
                const i = y * w + x;
                if (mask[i] && countSkeletonNeighbours(mask, i, nb) === 1)
                    ends.push(i);
            }
        const doomed = [];
        for (const end of ends) {
            const branch = traceEndBranch(grid, end, nb);
            if (branch.junction < 0)
                continue;
            // A spur's discs stay inside the junction's disc (a corner bisector pokes out by ~0.41 of it at a right angle);
            // a real stroke, however short, carries its disc beyond it.
            const jx = branch.junction % w, jy = Math.floor(branch.junction / w), junctionHalf = grid.readHalfWidth(branch.junction);
            let reach = 0;
            for (const q of branch.path)
                reach = Math.max(reach, Math.hypot((q % w) - jx, Math.floor(q / w) - jy) + grid.readHalfWidth(q));
            if (branch.length < minSpurPx || reach - junctionHalf < SPUR_DISC_EXCESS * junctionHalf + minSpurPx / 3)
                doomed.push(branch.path);
        }
        if (!doomed.length)
            return;
        for (const path of doomed)
            for (const i of path)
                mask[i] = 0;
        removeStaircaseCorners(mask, w, h);
    }
}
/** Drops specks: tiny skeleton components inside thin ink (a dot of a thick font stays). */
function removeTinySkeletonComponents(grid, minPx) {
    const { mask, w, h } = grid;
    const nb = listNeighbourOffsets(w);
    const seen = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) {
        if (!mask[i] || seen[i])
            continue;
        const members = [i];
        seen[i] = 1;
        for (let q = 0; q < members.length && members.length <= minPx; q++) {
            for (let k = 0; k < 8; k++) {
                const j = members[q] + nb[k];
                if (mask[j] && !seen[j]) {
                    seen[j] = 1;
                    members.push(j);
                }
            }
        }
        if (members.length < minPx && grid.readHalfWidth(i) < MIN_COMPONENT_HALF_WIDTH_PX)
            for (const j of members)
                mask[j] = 0;
    }
}
/**
 * Distance (texels) from every texel centre to the nearest centre-line point: exact within NEAR_TEXELS of the line;
 * farther out, an exact EDT seeded with those near distances (it can only underestimate, by under 0.1 texel there).
 */
function measureDistanceToPoints(w, h, xs, ys) {
    const near = new Float32Array(w * h).fill(FAR);
    for (let p = 0; p < xs.length; p++) {
        const px = xs[p], py = ys[p];
        const x0 = Math.max(0, Math.ceil(px - NEAR_TEXELS)), x1 = Math.min(w - 1, Math.floor(px + NEAR_TEXELS));
        const y0 = Math.max(0, Math.ceil(py - NEAR_TEXELS)), y1 = Math.min(h - 1, Math.floor(py + NEAR_TEXELS));
        for (let y = y0; y <= y1; y++)
            for (let x = x0; x <= x1; x++) {
                const dx = x - px, dy = y - py, d = Math.sqrt(dx * dx + dy * dy), i = y * w + x;
                if (d < near[i])
                    near[i] = d;
            }
    }
    const seeds = new Float64Array(w * h);
    for (let i = 0; i < seeds.length; i++)
        seeds[i] = near[i] <= NEAR_TEXELS ? near[i] * near[i] : 1e20;
    const far = measureDistanceFromSquaredSeeds(w, h, seeds);
    for (let i = 0; i < far.length; i++)
        if (near[i] <= NEAR_TEXELS)
            far[i] = near[i];
    return far;
}
/** The texels of `sdf` that hold ink, grown by `pad`, or null when the window is empty. */
function findInkBounds(sdf, pad) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let y = 0; y < sdf.height; y++)
        for (let x = 0; x < sdf.width; x++) {
            if (sdf.data[y * sdf.width + x] <= -0.5)
                continue;
            if (x < x0)
                x0 = x;
            if (x > x1)
                x1 = x;
            if (y < y0)
                y0 = y;
            if (y > y1)
                y1 = y;
        }
    if (x1 < x0)
        return null;
    return { x0: Math.max(0, x0 - pad), y0: Math.max(0, y0 - pad), x1: Math.min(sdf.width - 1, x1 + pad), y1: Math.min(sdf.height - 1, y1 + pad) };
}
/** Every chain's points in texel space, densified to at most half a texel apart, as one point cloud. */
function collectAxisPoints(chains) {
    const xs = [], ys = [];
    for (const c of chains) {
        const n = c.xs.length;
        for (let i = 0; i < n; i++) {
            xs.push(c.xs[i]);
            ys.push(c.ys[i]);
            const j = i + 1 < n ? i + 1 : c.closed ? 0 : -1;
            if (j < 0)
                continue;
            const gap = Math.hypot(c.xs[j] - c.xs[i], c.ys[j] - c.ys[i]), parts = Math.ceil(gap / 0.5);
            for (let k = 1; k < parts; k++) {
                xs.push(c.xs[i] + ((c.xs[j] - c.xs[i]) * k) / parts);
                ys.push(c.ys[i] + ((c.ys[j] - c.ys[i]) * k) / parts);
            }
        }
    }
    return { xs: Float32Array.from(xs), ys: Float32Array.from(ys) };
}
function createFarField(w, h) {
    return { width: w, height: h, data: new Float32Array(w * h).fill(FAR) };
}
/**
 * Glass neon's tube path fields, on the texel grid of `compute`. The skeleton is thinned on a grid
 * of `deviceScale` px per CSS px (the texel grid is `scale`); `sdf` is the texel-grid signed distance, unblurred.
 * Corners are rounded to the material's bend radius (rule 1) before the centre-line distance is seeded.
 */
export function computeTubeFields(layout, compute, scale, deviceScale, sdf, request) {
    const { width: w, height: h } = sdf;
    const ink = findInkBounds(sdf, 2);
    const empty = { axis: createFarField(w, h), ends: null, clips: null };
    if (!ink)
        return empty;
    // Thinning grid: device resolution (capped), over the ink only.
    const inkTexels = (ink.x1 - ink.x0 + 1) * (ink.y1 - ink.y0 + 1);
    const f = Math.min(Math.max(1, deviceScale / scale), Math.sqrt(MAX_THIN_PIXELS / inkTexels));
    const region = {
        x: Math.floor((compute.x + ink.x0) * f),
        y: Math.floor((compute.y + ink.y0) * f),
        width: Math.ceil((ink.x1 - ink.x0 + 1) * f) + 2,
        height: Math.ceil((ink.y1 - ink.y0 + 1) * f) + 2,
    };
    const coverage = drawLayoutCoverage(layout, region, scale * f);
    const gw = region.width, gh = region.height;
    const mask = new Uint8Array(gw * gh);
    for (let y = 1; y < gh - 1; y++)
        for (let x = 1; x < gw - 1; x++)
            mask[y * gw + x] = coverage.data[y * gw + x] >= 0.5 ? 1 : 0;
    // Grid pixel centre → texel index space (texel i's centre at i).
    const toTexelX = (gx) => (gx + region.x) / f - compute.x - 0.5;
    const toTexelY = (gy) => (gy + region.y) / f - compute.y - 0.5;
    // Stroke half width (grid px) under a grid pixel: the texel SDF, bilinear.
    const readHalfWidth = (i) => {
        const tx = Math.min(w - 1.001, Math.max(0, toTexelX((i % gw) + 0.5))), ty = Math.min(h - 1.001, Math.max(0, toTexelY(Math.floor(i / gw) + 0.5)));
        const x0 = Math.floor(tx), y0 = Math.floor(ty), fx = tx - x0, fy = ty - y0, d = sdf.data, k = y0 * w + x0;
        const top = d[k] + (d[k + 1] - d[k]) * fx, bottom = d[k + w] + (d[k + w + 1] - d[k + w]) * fx;
        return Math.max(0, top + (bottom - top) * fy) * f;
    };
    const grid = { mask, w: gw, h: gh, readHalfWidth };
    thinMaskToSkeleton(mask, gw, gh);
    removeStaircaseCorners(mask, gw, gh);
    pruneSkeletonSpurs(grid, MIN_SPUR_PX);
    removeTinySkeletonComponents(grid, MIN_COMPONENT_PX);
    const graph = traceTubeGraph(mask, gw, gh);
    const gridPerCss = scale * f;
    const bendRadiusGrid = GLASS_NEON_RULES.bendRadiusD * request.tubeCssPx * gridPerCss;
    // Run planning: one continuously bent tube per stroke path, electrodes only at the runs' true ends (run-planning.ts).
    const { runs } = planTubeRuns(graph, (x, y) => readHalfWidth(Math.floor(y) * gw + Math.floor(x)));
    for (const run of runs) {
        smoothChainStaircase(run);
        clampChainCurvature(run, bendRadiusGrid);
    }
    weldButtEnds(runs, request.tubeCssPx * gridPerCss);
    const chains = runs.map((run) => describePlacedChain(run.xs.map(toTexelX), run.ys.map(toTexelY), run.closed, run.startFree, run.endFree));
    const points = collectAxisPoints(chains);
    if (!points.xs.length)
        return empty;
    // One binomial pass evens out the point-cloud scallops so the tube's thin rim stays smooth.
    const axis = blurDistanceField({ width: w, height: h, data: measureDistanceToPoints(w, h, points.xs, points.ys) });
    const tube = request.tubeCssPx * scale;
    const strokes = indexStrokePoints(chains, tube);
    joinTouchingFreeEnds(strokes, tube, (c) => runs[c].cut);
    const alongs = chains.map((c) => measureElectrodeAlong(c, tube));
    const anchor = { x: request.anchorCss.x * scale - compute.x - 0.5, y: request.anchorCss.y * scale - compute.y - 0.5 };
    const clips = placeSupportClips(strokes, alongs, tube, request.capCssPx * scale, anchor);
    return { axis, ends: computeElectrodeField(chains, alongs, axis, tube), clips: computeClipField(clips, w, h, tube) };
}
