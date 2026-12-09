// What hangs on glass neon's tube path besides light: electrodes and support clips (research rules 4 and 5).
// Everything here works in texels of the box's compute window and writes fields the shader reads
// (gl/shader-light.ts): B the electrode field and A the clip distance.
import { GLASS_NEON_RULES } from "./light.js";
import { measureChainArcLengths, measureChainCurvature } from "./tube-path.js";
const FAR = 1e4;
/** Arc lengths and curvature for a chain already in texel space. */
export function describePlacedChain(xs, ys, closed, startFree, endFree) {
    const arc = measureChainArcLengths(xs, ys);
    const step = arc.length > 1 ? arc[arc.length - 1] / (arc.length - 1) : 1;
    const curvature = measureChainCurvature(xs, ys, closed, Math.max(2, Math.round(1.5 / Math.max(step, 1e-3))));
    for (let i = 0; i < curvature.length; i++)
        curvature[i] = curvature[i] / Math.max(step, 1e-3);
    return { xs, ys, closed, arc, length: arc[arc.length - 1] ?? 0, startFree, endFree, curvature };
}
function hashStrokeCell(index, x, y) {
    return Math.floor(y / index.cell) * 100003 + Math.floor(x / index.cell);
}
export function indexStrokePoints(chains, cell) {
    const index = { chains, cell: Math.max(1, cell), buckets: new Map() };
    chains.forEach((chain, c) => {
        for (let i = 0; i < chain.xs.length; i += 2) {
            const k = hashStrokeCell(index, chain.xs[i], chain.ys[i]);
            let list = index.buckets.get(k);
            if (!list)
                index.buckets.set(k, (list = []));
            list.push({ c, i });
        }
    });
    return index;
}
/** Whether another stroke (another chain, or this chain more than 3 × reach along it) passes within `reach` of point i. */
export function findNearbyOtherStroke(index, c, i, reach) {
    const chain = index.chains[c], x = chain.xs[i], y = chain.ys[i];
    const span = Math.ceil(reach / index.cell);
    for (let dy = -span; dy <= span; dy++)
        for (let dx = -span; dx <= span; dx++) {
            for (const q of index.buckets.get(hashStrokeCell(index, x + dx * index.cell, y + dy * index.cell)) ?? []) {
                const other = index.chains[q.c];
                const gap = Math.abs(other.arc[q.i] - chain.arc[i]);
                // Along a loop the stretch either side of the cut is the same stroke.
                if (q.c === c && (gap < 3 * reach || (chain.closed && chain.length - gap < 3 * reach)))
                    continue;
                if (Math.hypot(other.xs[q.i] - x, other.ys[q.i] - y) < reach)
                    return true;
            }
        }
    return false;
}
/**
 * Clears the free flag of ends that touch another stroke (within one tube diameter): there the skeleton broke where
 * the glyph's ink joins, and a real tube runs on. Planned cuts (run-planning.ts) keep their electrodes.
 */
export function joinTouchingFreeEnds(index, tube, isPlannedCut) {
    index.chains.forEach((chain, c) => {
        if (isPlannedCut(c))
            return;
        if (chain.startFree && findNearbyOtherStroke(index, c, 0, tube))
            chain.startFree = false;
        if (chain.endFree && findNearbyOtherStroke(index, c, chain.xs.length - 1, tube))
            chain.endFree = false;
    });
}
/** Electrode and fade length, and how far the end field must be exact (texels). */
function measureElectrodeReach(tube) {
    const span = (GLASS_NEON_RULES.electrodeD + GLASS_NEON_RULES.fadeD) * tube;
    return { span, limit: span + (GLASS_NEON_RULES.glowDimD + 0.6) * tube };
}
/** Stamps of the electrode field lie this far apart along the tube (texels): the field is 1-Lipschitz, so sparse stamps
 * only overestimate it by about half the gap. */
function measureElectrodeStampGap(tube) {
    return Math.max(1, 0.12 * tube);
}
/**
 * Distance (texels) from each point to the chain's nearest free end, scaled up on short chains so both electrodes and
 * their fades fit; Infinity where the chain has no free end. A dot or a stub shorter than one electrode span stays lit
 * (it is fed from behind).
 */
export function measureElectrodeAlong(chain, tube) {
    const n = chain.xs.length, out = new Float64Array(n).fill(Infinity);
    const { span } = measureElectrodeReach(tube);
    if ((!chain.startFree && !chain.endFree) || chain.length < span)
        return out;
    const room = chain.startFree && chain.endFree ? 0.4 * chain.length : 0.8 * chain.length;
    const q = Math.max(1, span / Math.max(room, 1e-6));
    for (let i = 0; i < n; i++) {
        const fromStart = chain.startFree ? chain.arc[i] : Infinity, fromEnd = chain.endFree ? chain.length - chain.arc[i] : Infinity;
        out[i] = Math.min(fromStart, fromEnd) * q;
    }
    return out;
}
/**
 * The electrode field (B, texels): min over end points p of (along_p + |x - p|), minus the distance to the axis. On the
 * tube it is the distance along it from the free end; beside another tube it grows, so it is continuous everywhere.
 * Exact out to the reach the shader dims; FAR beyond.
 */
export function computeElectrodeField(chains, alongs, axis, tube) {
    const { width: w, height: h } = axis;
    const { limit } = measureElectrodeReach(tube);
    const gap = measureElectrodeStampGap(tube);
    const field = new Float32Array(w * h).fill(FAR);
    let any = false;
    chains.forEach((chain, c) => {
        const along = alongs[c];
        let lastArc = -Infinity;
        for (let i = 0; i < chain.xs.length; i++) {
            const a = along[i];
            if (!(a < limit))
                continue;
            if (Math.abs(chain.arc[i] - lastArc) < gap && i !== chain.xs.length - 1)
                continue;
            lastArc = chain.arc[i];
            any = true;
            const px = chain.xs[i], py = chain.ys[i], rho = limit - a;
            const x0 = Math.max(0, Math.ceil(px - rho)), x1 = Math.min(w - 1, Math.floor(px + rho));
            const y0 = Math.max(0, Math.ceil(py - rho)), y1 = Math.min(h - 1, Math.floor(py + rho));
            const rho2 = rho * rho;
            for (let y = y0; y <= y1; y++) {
                const dy = y - py, row = y * w;
                for (let x = x0; x <= x1; x++) {
                    const dx = x - px, d2 = dx * dx + dy * dy;
                    if (d2 > rho2)
                        continue;
                    const v = a + Math.sqrt(d2);
                    if (v < field[row + x])
                        field[row + x] = v;
                }
            }
        }
    });
    if (any)
        for (let k = 0; k < field.length; k++)
            if (field[k] < FAR)
                field[k] = Math.max(0, field[k] - axis.data[k]);
    return { width: w, height: h, data: field };
}
/** The index of the chain point `target` texels along it from one end (searching on to a straight stretch), or -1. */
function findStraightPointFrom(chain, fromStart, target, bendRadius, tube) {
    const n = chain.xs.length;
    for (let k = 0; k < n; k++) {
        const i = fromStart ? k : n - 1 - k;
        const s = fromStart ? chain.arc[i] : chain.length - chain.arc[i];
        if (s < target)
            continue;
        if (s > target + 1.5 * tube || chain.length - s < tube)
            return -1;
        if (chain.curvature[i] * bendRadius < 0.5)
            return i;
    }
    return -1;
}
/**
 * Support clips (texel points): one just past each electrode's fade (code: within 150 mm of it), then one per cell of
 * a grid anchored to the box (about a letter apart), on straight stretches away from nodes and electrodes. The grid
 * keeps placement local, so re-rendering a window while typing finds the same clips.
 */
export function placeSupportClips(index, alongs, tube, cap, anchor) {
    const R = GLASS_NEON_RULES, chains = index.chains;
    // Clips sit on a stroke with room around it: none where another stroke passes close (junctions, crossings).
    const isClear = (c, i) => !findNearbyOtherStroke(index, c, i, 1.6 * tube);
    const { span } = measureElectrodeReach(tube);
    const bendRadius = R.bendRadiusD * tube, spacing = R.clipSpacingCap * cap;
    const clips = [];
    chains.forEach((chain, c) => {
        if (!Number.isFinite(alongs[c][0]) && !Number.isFinite(alongs[c][chain.xs.length - 1]))
            return;
        const room = chain.startFree && chain.endFree ? 0.4 * chain.length : 0.8 * chain.length;
        const target = span / Math.max(1, span / Math.max(room, 1e-6)) + R.electrodeClipD * tube;
        for (const fromStart of [true, false]) {
            if (!(fromStart ? chain.startFree : chain.endFree))
                continue;
            if (chain.startFree && chain.endFree && target > 0.5 * chain.length)
                continue;
            const i = findStraightPointFrom(chain, fromStart, target, bendRadius, tube);
            if (i >= 0 && isClear(c, i))
                clips.push({ x: chain.xs[i], y: chain.ys[i] });
        }
    });
    const electrodeClips = clips.length;
    const best = new Map();
    chains.forEach((chain, c) => {
        const along = alongs[c];
        for (let i = 0; i < chain.xs.length; i++) {
            if (chain.curvature[i] * bendRadius >= 0.5 || along[i] < span + 0.5 * tube)
                continue;
            if (!chain.closed && (chain.arc[i] < tube || chain.length - chain.arc[i] < tube))
                continue;
            const x = chain.xs[i], y = chain.ys[i];
            const cx = Math.floor((x - anchor.x) / spacing), cy = Math.floor((y - anchor.y) / spacing);
            const d = Math.hypot(x - anchor.x - (cx + 0.5) * spacing, y - anchor.y - (cy + 0.5) * spacing);
            if (d > 0.5 * spacing)
                continue;
            const key = `${cx},${cy}`, prev = best.get(key);
            if ((!prev || d < prev.d) && isClear(c, i))
                best.set(key, { c, i, d });
        }
    });
    const cells = [...best.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1));
    for (const [, cand] of cells) {
        const p = { x: chains[cand.c].xs[cand.i], y: chains[cand.c].ys[cand.i] };
        let free = true;
        for (let k = 0; k < clips.length && free; k++) {
            const q = clips[k], gap = k < electrodeClips ? 0.55 * spacing : 0.5 * spacing;
            if (Math.hypot(p.x - q.x, p.y - q.y) < gap)
                free = false;
        }
        if (free)
            clips.push(p);
    }
    return clips;
}
/** Distance (texels) to the nearest clip centre, exact out to the clip's post shadow; FAR beyond. */
export function computeClipField(clips, width, height, tube) {
    const R = GLASS_NEON_RULES;
    const field = new Float32Array(width * height).fill(FAR);
    const rho = (R.standoffD * R.shadowSlope + R.clipWidthD + 1.0) * tube;
    for (const c of clips) {
        const x0 = Math.max(0, Math.ceil(c.x - rho)), x1 = Math.min(width - 1, Math.floor(c.x + rho));
        const y0 = Math.max(0, Math.ceil(c.y - rho)), y1 = Math.min(height - 1, Math.floor(c.y + rho));
        for (let y = y0; y <= y1; y++)
            for (let x = x0; x <= x1; x++) {
                const d = Math.hypot(x - c.x, y - c.y), k = y * width + x;
                if (d <= rho && d < field[k])
                    field[k] = d;
            }
    }
    return { width, height, data: field };
}
