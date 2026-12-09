// Run planning for glass neon (research rule 3, per letter): turns the skeleton's TubeGraph into runs, each one
// continuously bent tube with an electrode at its two true ends only. Steps: merge the few-pixel junction clusters
// thinning leaves, prune apex and corner spurs (a short free arm pointing out of a sharp V), then pair the chain ends
// at every junction so the tube continues straight through (smallest turn first). Unpaired ends at a junction butt
// against the tube they meet (welded, no electrode); a run that closes on itself (O, D bowl) is cut at its lowest
// point, so both electrodes sit there back to back. Cross-letter jumpers would join run ends; they are out of scope.
import { measureChainArcLengths } from "./tube-path.js";
/** Chains this short (points) between two junction pixels are one junction blob, not a stroke. */
const CLUSTER_CHAIN_POINTS = 4;
/** A free arm shorter than this many junction half widths, pointing out of a V, is a spur. */
const SPUR_MAX_HALF_WIDTHS = 2.6;
/** The two other arms form a V (not a T) when the angle between them is under this (radians). */
const SPUR_V_ANGLE = (100 * Math.PI) / 180;
/** The spur points out of the V's tip, along its bisector: cosine against the reversed bisector at least this (a T or
 * A leg arm is ~35-45 degrees off it). */
const SPUR_BISECTOR_COS = 0.9;
/** Chain ends meeting at a junction continue into each other only up to this turn (radians). */
const MAX_PAIR_TURN = (150 * Math.PI) / 180;
/** Union-find root of a node id. */
function findClusterRoot(parent, i) {
    while (parent[i] !== i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}
/** Merges junction pixels joined by tiny chains into one node per cluster; returns the surviving chains, renumbered. */
function mergeJunctionClusters(graph) {
    const parent = Int32Array.from(graph.nodes, (_, i) => i);
    const kept = [];
    for (const c of graph.chains) {
        const tiny = !c.closed && c.startNode >= 0 && c.endNode >= 0 && c.xs.length <= CLUSTER_CHAIN_POINTS
            && graph.nodes[c.startNode].degree >= 3 && graph.nodes[c.endNode].degree >= 3;
        if (tiny)
            parent[findClusterRoot(parent, c.startNode)] = findClusterRoot(parent, c.endNode);
        else
            kept.push(c);
    }
    const sums = new Map();
    graph.nodes.forEach((node, i) => {
        const r = findClusterRoot(parent, i), s = sums.get(r) ?? { x: 0, y: 0, n: 0 };
        s.x += node.x;
        s.y += node.y;
        s.n++;
        sums.set(r, s);
    });
    const ids = new Map();
    const nodes = [];
    for (const [r, s] of sums) {
        ids.set(r, nodes.length);
        nodes.push({ x: s.x / s.n, y: s.y / s.n, degree: 0 });
    }
    const remap = (n) => (n < 0 ? -1 : ids.get(findClusterRoot(parent, n)));
    const chains = kept.map((c) => ({ ...c, startNode: remap(c.startNode), endNode: remap(c.endNode) }));
    countNodeDegrees(nodes, chains);
    return { nodes, chains };
}
function countNodeDegrees(nodes, chains) {
    for (const n of nodes)
        n.degree = 0;
    for (const c of chains) {
        if (c.startNode >= 0)
            nodes[c.startNode].degree++;
        if (c.endNode >= 0)
            nodes[c.endNode].degree++;
    }
}
/** Arc length of a chain (grid px). */
function measureChainLength(c) {
    let s = 0;
    for (let i = 1; i < c.xs.length; i++)
        s += Math.hypot(c.xs[i] - c.xs[i - 1], c.ys[i] - c.ys[i - 1]);
    return s;
}
/** Unit direction leaving the node along a chain end, sampled `reach` px along it (or at its far end). */
function measureEndDirection(c, side, reach) {
    const n = c.xs.length, at = (k) => (side === 0 ? k : n - 1 - k);
    const x0 = c.xs[at(0)], y0 = c.ys[at(0)];
    let s = 0, k = 1;
    for (; k < n - 1; k++) {
        s += Math.hypot(c.xs[at(k)] - c.xs[at(k - 1)], c.ys[at(k)] - c.ys[at(k - 1)]);
        if (s >= reach)
            break;
    }
    const dx = c.xs[at(Math.min(k, n - 1))] - x0, dy = c.ys[at(Math.min(k, n - 1))] - y0, d = Math.hypot(dx, dy);
    return d > 1e-6 ? { x: dx / d, y: dy / d } : { x: 0, y: 0 };
}
/** The chain ends incident to each node. */
function listNodeEnds(graph) {
    const out = graph.nodes.map(() => []);
    graph.chains.forEach((c, chain) => {
        if (c.closed)
            return;
        if (c.startNode >= 0)
            out[c.startNode].push({ chain, side: 0 });
        if (c.endNode >= 0)
            out[c.endNode].push({ chain, side: 1 });
    });
    return out;
}
/**
 * Drops spurs the pixel pruning left: at a 3-way node, a free arm shorter than a few half widths that points out of
 * the V the other two arms form (an M or N apex, a square corner). A T or an E arm (the others run straight) stays.
 */
function pruneApexSpurs(graph, readHalfWidth) {
    const ends = listNodeEnds(graph), doomed = new Set();
    graph.nodes.forEach((node, id) => {
        const here = ends[id];
        if (here.length !== 3)
            return;
        const hw = Math.max(1, readHalfWidth(node.x, node.y));
        for (let k = 0; k < 3; k++) {
            const spur = here[k], c = graph.chains[spur.chain];
            const far = spur.side === 0 ? c.endNode : c.startNode;
            if (far >= 0 && graph.nodes[far].degree !== 1)
                continue;
            if (measureChainLength(c) > SPUR_MAX_HALF_WIDTHS * hw)
                continue;
            const a = here[(k + 1) % 3], b = here[(k + 2) % 3];
            const u = measureEndDirection(graph.chains[a.chain], a.side, 2 * hw), v = measureEndDirection(graph.chains[b.chain], b.side, 2 * hw);
            if (Math.acos(Math.max(-1, Math.min(1, u.x * v.x + u.y * v.y))) > SPUR_V_ANGLE)
                continue;
            const bx = -(u.x + v.x), by = -(u.y + v.y), bl = Math.hypot(bx, by), s = measureEndDirection(c, spur.side, hw);
            if (bl < 1e-6 || (s.x * bx + s.y * by) / bl < SPUR_BISECTOR_COS)
                continue;
            doomed.add(spur.chain);
            break;
        }
    });
    if (!doomed.size)
        return graph;
    const chains = graph.chains.filter((_, i) => !doomed.has(i));
    const nodes = graph.nodes.map((n) => ({ ...n }));
    countNodeDegrees(nodes, chains);
    return { nodes, chains };
}
/** Pairs chain ends at each node, straightest continuation first; returns partner end keys (chain * 2 + side) or -1. */
function pairJunctionEnds(graph, readHalfWidth) {
    const partner = new Int32Array(graph.chains.length * 2).fill(-1);
    const ends = listNodeEnds(graph);
    graph.nodes.forEach((node, id) => {
        const here = ends[id];
        if (here.length < 2)
            return;
        const hw = Math.max(1, readHalfWidth(node.x, node.y));
        const dirs = here.map((e) => measureEndDirection(graph.chains[e.chain], e.side, 1.5 * hw));
        const pairs = [];
        for (let a = 0; a < here.length; a++)
            for (let b = a + 1; b < here.length; b++) {
                // Continuing from arm a into arm b turns by the angle between a's reversed direction and b's.
                const cos = -(dirs[a].x * dirs[b].x + dirs[a].y * dirs[b].y);
                const turn = Math.acos(Math.max(-1, Math.min(1, cos)));
                if (here.length === 2 || turn <= MAX_PAIR_TURN)
                    pairs.push({ a, b, turn });
            }
        pairs.sort((p, q) => p.turn - q.turn);
        const taken = new Uint8Array(here.length);
        for (const p of pairs) {
            if (taken[p.a] || taken[p.b])
                continue;
            taken[p.a] = taken[p.b] = 1;
            const ka = here[p.a].chain * 2 + here[p.a].side, kb = here[p.b].chain * 2 + here[p.b].side;
            partner[ka] = kb;
            partner[kb] = ka;
        }
    });
    return partner;
}
/** Appends a chain's points to a run, oriented from `side`, skipping a first point equal to the run's last. */
function appendChainPoints(xs, ys, c, side) {
    const n = c.xs.length;
    for (let k = 0; k < n; k++) {
        const i = side === 0 ? k : n - 1 - k;
        if (xs.length && xs[xs.length - 1] === c.xs[i] && ys[ys.length - 1] === c.ys[i])
            continue;
        xs.push(c.xs[i]);
        ys.push(c.ys[i]);
    }
}
/** Rotates a closed run so it starts (and is cut) at its lowest point: both electrodes meet there. */
function cutLoopAtLowestPoint(xs, ys) {
    let low = 0;
    for (let i = 1; i < ys.length; i++)
        if (ys[i] > ys[low])
            low = i;
    const n = xs.length;
    return { xs: Float64Array.from({ length: n }, (_, k) => xs[(low + k) % n]), ys: Float64Array.from({ length: n }, (_, k) => ys[(low + k) % n]) };
}
/** Splits an open run with butt ends at its lowest inner point into two runs whose free ends meet there. */
function splitRunAtLowestPoint(xs, ys, startNode, endNode) {
    const n = xs.length;
    let low = Math.min(2, n - 1);
    for (let i = low; i < n - 2; i++)
        if (ys[i] > ys[low])
            low = i;
    return [
        { xs: Float64Array.from(xs.slice(0, low + 1)), ys: Float64Array.from(ys.slice(0, low + 1)), closed: false, startNode, endNode: -1, startFree: false, endFree: true, cut: true },
        { xs: Float64Array.from(xs.slice(low)), ys: Float64Array.from(ys.slice(low)), closed: false, startNode: -1, endNode, startFree: true, endFree: false, cut: true },
    ];
}
/** Whether an open chain end is a true free end (no node, or a degree-1 node). */
function isFreeChainEnd(graph, c, side) {
    const node = side === 0 ? c.startNode : c.endNode;
    return node < 0 || graph.nodes[node].degree <= 1;
}
/** Connected glyph parts (chain → component id) and the components that have at least one free end. */
function findLitComponents(graph) {
    const parent = Int32Array.from(graph.nodes, (_, i) => i);
    for (const c of graph.chains) {
        if (c.startNode >= 0 && c.endNode >= 0)
            parent[findClusterRoot(parent, c.startNode)] = findClusterRoot(parent, c.endNode);
    }
    const componentOf = new Int32Array(graph.chains.length), litComponents = new Set();
    graph.chains.forEach((c, i) => {
        const node = c.startNode >= 0 ? c.startNode : c.endNode;
        componentOf[i] = node >= 0 ? findClusterRoot(parent, node) : -1 - i;
        if (!c.closed && (isFreeChainEnd(graph, c, 0) || isFreeChainEnd(graph, c, 1)))
            litComponents.add(componentOf[i]);
    });
    return { componentOf, litComponents };
}
/** Walks the paired chains into runs: open runs from every unpaired end, then the cycles that remain. */
function walkTubeRuns(graph, partner) {
    const visited = new Uint8Array(graph.chains.length), runs = [];
    const { componentOf, litComponents } = findLitComponents(graph);
    const follow = (startKey) => {
        const xs = [], ys = [];
        let key = startKey, chains = 0;
        for (;; chains++) {
            const chain = key >> 1, side = (key & 1);
            visited[chain] = 1;
            appendChainPoints(xs, ys, graph.chains[chain], side);
            const exitKey = chain * 2 + (1 - side), next = partner[exitKey];
            if (next < 0)
                return { xs, ys, exitKey, cycle: false, chains: chains + 1 };
            if (visited[next >> 1])
                return { xs, ys, exitKey, cycle: true, chains: chains + 1 };
            key = next;
        }
    };
    graph.chains.forEach((c, chain) => {
        if (c.closed || visited[chain])
            return;
        for (const side of [0, 1]) {
            if (visited[chain] || partner[chain * 2 + side] >= 0)
                continue;
            const walk = follow(chain * 2 + side);
            const last = graph.chains[walk.exitKey >> 1];
            const startNode = side === 0 ? c.startNode : c.endNode, endNode = (walk.exitKey & 1) === 0 ? last.startNode : last.endNode;
            // A run leaving and re-entering the same junction (a B's bowls) is a loop: cut it low like an O, so it gets lit.
            if (startNode >= 0 && startNode === endNode && graph.nodes[startNode].degree > 1) {
                runs.push({ ...cutLoopAtLowestPoint(walk.xs, walk.ys), closed: true, startNode: -1, endNode: -1, startFree: true, endFree: true, cut: true });
                continue;
            }
            const startFree = isFreeChainEnd(graph, c, side), endFree = isFreeChainEnd(graph, last, (walk.exitKey & 1));
            // A run through several strokes in a glyph part without any free end (a B) would be unlit glass: cut it at its
            // lowest point like an O, so both electrodes sit there back to back. A lone bar butting at both ends (an A's
            // crossbar) and joined script (lit from its free ends) stay fed from behind.
            if (!startFree && !endFree && walk.chains > 1 && !litComponents.has(componentOf[chain])) {
                runs.push(...splitRunAtLowestPoint(walk.xs, walk.ys, startNode, endNode));
                continue;
            }
            runs.push({ xs: Float64Array.from(walk.xs), ys: Float64Array.from(walk.ys), closed: false, startNode, endNode, startFree, endFree, cut: false });
        }
    });
    graph.chains.forEach((c, chain) => {
        if (visited[chain])
            return;
        let xs, ys;
        if (c.closed) {
            visited[chain] = 1;
            xs = Array.from(c.xs);
            ys = Array.from(c.ys);
        }
        else
            ({ xs, ys } = follow(chain * 2));
        if (!c.closed && xs.length > 1 && xs[0] === xs[xs.length - 1] && ys[0] === ys[ys.length - 1]) {
            xs.pop();
            ys.pop();
        }
        const cut = cutLoopAtLowestPoint(xs, ys);
        runs.push({ ...cut, closed: true, startNode: -1, endNode: -1, startFree: true, endFree: true, cut: true });
    });
    return runs;
}
/** Plans the glass runs of a skeleton graph (grid px): junction blobs merged, apex spurs pruned, ends paired. */
export function planTubeRuns(graph, readHalfWidth) {
    const planned = pruneApexSpurs(mergeJunctionClusters(graph), readHalfWidth);
    const partner = pairJunctionEnds(planned, readHalfWidth);
    return { runs: walkTubeRuns(planned, partner), graph: planned };
}
/**
 * Welds each butt end (a run end at a junction, not an electrode) onto the nearest other tube after smoothing moved
 * it: the last stretch of the run (about `reach` px) shifts by a falloff so the end lands on that tube's centre line.
 */
export function weldButtEnds(runs, reach) {
    runs.forEach((run, r) => {
        if (run.closed)
            return;
        for (const side of [0, 1]) {
            if (side === 0 ? run.startFree : run.endFree)
                continue;
            const n = run.xs.length, end = side === 0 ? 0 : n - 1;
            const ex = run.xs[end], ey = run.ys[end];
            let best = Infinity, tx = ex, ty = ey;
            runs.forEach((other, o) => {
                for (let i = 0; i < other.xs.length; i++) {
                    // Skip this run's own stretch near the end (it would always win).
                    if (o === r && Math.abs(i - end) * 1.0 < 3 * reach)
                        continue;
                    const d = Math.hypot(other.xs[i] - ex, other.ys[i] - ey);
                    if (d < best) {
                        best = d;
                        tx = other.xs[i];
                        ty = other.ys[i];
                    }
                }
            });
            if (!(best > 0.5 && best < reach))
                continue;
            const dx = tx - ex, dy = ty - ey;
            const arc = measureChainArcLengths(run.xs, run.ys), total = arc[n - 1];
            for (let k = 0; k < n; k++) {
                const i = side === 0 ? k : n - 1 - k;
                const t = 1 - (side === 0 ? arc[i] : total - arc[i]) / (2 * reach);
                if (t <= 0)
                    break;
                run.xs[i] = run.xs[i] + dx * t;
                run.ys[i] = run.ys[i] + dy * t;
            }
        }
    });
}
