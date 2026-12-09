// Switch-on sequences ("lit-up time", neon-realism-research.html rules 9 and 11): a lit box starts unlit, strikes
// with a few flickers and comes up to full. Clear neon (red, orange) lights almost at once; mercury colours warm up
// over seconds, one end first; LED flex fades on; a backlight halo fades in. The surface asks for each box's state per
// frame and redraws only animating boxes; once every box is done, nothing runs. Lit glass neon then flickers now and
// then: a timer (5–15 s) starts a short event, and frames run only during it.
import { isClearNeonColour } from "./light.js";
export const FULLY_LIT = { level: 1, warm: 1, warmsFromLeft: true };
/** Switched off: the unlit look (milky phosphor, clear glass, silicone, no halo). */
export const SWITCHED_OFF = { level: 0, warm: 1, warmsFromLeft: true };
/** A random number in [lo, hi). */
function pickBetween(lo, hi) {
    return lo + Math.random() * (hi - lo);
}
function easeSmoothly(t) {
    const c = Math.min(1, Math.max(0, t));
    return c * c * (3 - 2 * c);
}
/** 1–3 short irregular flashes inside `strikeMs`, from `firstLevel` up. */
function planStrikeFlickers(strikeMs, count, firstLevel) {
    const flickers = [];
    const slot = strikeMs / count;
    for (let i = 0; i < count; i++) {
        const at = i * slot + pickBetween(0, slot * 0.35);
        flickers.push({ at, forMs: pickBetween(slot * 0.25, slot * 0.55), level: pickBetween(firstLevel, firstLevel + 0.45) });
    }
    return flickers;
}
/** The switch-on timeline of one box (mode and colour decide its kind), starting after `delayMs`. */
function planSwitchOn(mode, colour, delayMs) {
    const startMs = delayMs, anchored = false, warmsFromLeft = Math.random() < 0.5;
    if (mode === "neon") {
        const strikeMs = pickBetween(150, 300);
        const strike = planStrikeFlickers(strikeMs, 1 + Math.floor(Math.random() * 3), 0.35);
        const clear = isClearNeonColour(colour);
        const riseMs = clear ? pickBetween(40, 80) : 0;
        const warmMs = clear ? 0 : pickBetween(1500, 3000);
        return { anchored, startMs, strike, riseAt: strikeMs, riseMs, warmMs, warmsFromLeft, endMs: startMs + strikeMs + riseMs + warmMs };
    }
    if (mode === "ledflex") {
        // A tiny flicker as the driver starts, then a fade.
        const strike = [{ at: 0, forMs: 30, level: 0.2 }];
        const riseMs = pickBetween(200, 400);
        return { anchored, startMs, strike, riseAt: 60, riseMs, warmMs: 0, warmsFromLeft, endMs: startMs + 60 + riseMs };
    }
    const riseMs = pickBetween(300, 600);
    return { anchored, startMs, strike: [], riseAt: 0, riseMs, warmMs: 0, warmsFromLeft, endMs: startMs + riseMs };
}
/** The box's light at `now` under its plan. */
function measurePlannedState(plan, now) {
    const t = now - plan.startMs;
    if (!plan.anchored || t < 0)
        return { level: 0, warm: 0, warmsFromLeft: plan.warmsFromLeft };
    if (t < plan.riseAt) {
        const flash = plan.strike.find((f) => t >= f.at && t < f.at + f.forMs);
        return { level: flash ? flash.level : 0, warm: 0, warmsFromLeft: plan.warmsFromLeft };
    }
    const level = plan.riseMs > 0 ? easeSmoothly((t - plan.riseAt) / plan.riseMs) : 1;
    const warm = plan.warmMs > 0 ? easeSmoothly((t - plan.riseAt) / plan.warmMs) : 1;
    return { level, warm, warmsFromLeft: plan.warmsFromLeft };
}
/**
 * The switch-off timeline of one box. Glass neon stutters for 60–140 ms, then clear neon (red, orange) cuts in
 * 120–200 ms and mercury colours die over 300–450 ms with an afterglow. LED flex fades in about 150 ms, a backlight
 * in about 300 ms.
 */
function planSwitchOff(mode, colour, delayMs) {
    const base = { anchored: false, startMs: delayMs };
    if (mode === "neon") {
        const stutterMs = pickBetween(60, 140), clear = isClearNeonColour(colour);
        const stutter = planStrikeFlickers(stutterMs, 1 + Math.floor(Math.random() * 2), 0.25);
        const fadeMs = clear ? pickBetween(120, 200) : pickBetween(300, 450);
        return { ...base, stutter, fadeAt: stutterMs, fadeMs, afterglow: !clear, endMs: delayMs + stutterMs + fadeMs };
    }
    const fadeMs = mode === "ledflex" ? pickBetween(130, 170) : pickBetween(260, 340);
    return { ...base, stutter: [], fadeAt: 0, fadeMs, afterglow: false, endMs: delayMs + fadeMs };
}
/** The level of a switching-off box at `now`: full, stuttering (dips between flashes), then fading out. */
function measureSwitchOffLevel(plan, now) {
    const t = now - plan.startMs;
    if (!plan.anchored || t < 0)
        return 1;
    if (t < plan.fadeAt)
        return plan.stutter.some((f) => t >= f.at && t < f.at + f.forMs) ? 0.15 : 1;
    const u = Math.min(1, (t - plan.fadeAt) / plan.fadeMs);
    // Afterglow: most of the light goes in the first third, a dim tail lingers to the end.
    return plan.afterglow ? 0.75 * (1 - u) ** 4 + 0.25 * (1 - u) ** 1.5 : 1 - easeSmoothly(u);
}
/**
 * One idle flicker. Clear neon (red, orange): one or two crisp blips of 30–80 ms. Mercury colours: one or two softer
 * dips, or about one time in six a slow "breath" of about 600 ms.
 */
function planFlickerEvent(colour) {
    const clear = isClearNeonColour(colour);
    const dips = [];
    if (!clear && Math.random() < 1 / 6)
        dips.push({ at: 0, forMs: pickBetween(500, 700), depth: pickBetween(0.12, 0.22), soft: true });
    else {
        const count = Math.random() < 0.35 ? 2 : 1;
        let at = 0;
        for (let i = 0; i < count; i++) {
            const forMs = clear ? pickBetween(30, 80) : pickBetween(70, 160);
            dips.push({ at, forMs, depth: pickBetween(0.15, 0.4), soft: !clear });
            at += forMs + pickBetween(40, 110);
        }
    }
    const last = dips[dips.length - 1];
    return { anchored: false, startMs: 0, endMs: last.at + last.forMs, dips };
}
/** The level under a flicker event at `now`: 1 between and around its dips. */
function measureFlickerLevel(event, now) {
    if (!event.anchored)
        return 1;
    const t = now - event.startMs;
    let drop = 0;
    for (const dip of event.dips) {
        const u = (t - dip.at) / dip.forMs;
        if (u <= 0 || u >= 1)
            continue;
        const shape = dip.soft ? Math.sin(Math.PI * u) ** 2 : Math.min(1, u * dip.forMs / 8, (1 - u) * dip.forMs / 8);
        drop = Math.max(drop, dip.depth * shape);
    }
    return 1 - drop;
}
/** Restarts the clock of a plan or event made since the last frame: it starts now. */
function anchorAtFrame(timed, now) {
    if (!timed.anchored)
        Object.assign(timed, { anchored: true, startMs: timed.startMs + now, endMs: timed.endMs + now });
}
const prefersReducedMotion = typeof matchMedia === "function" ? matchMedia("(prefers-reduced-motion: reduce)") : null;
const IDLE_FLICKER_GAP_MS = [5000, 15000];
export class LightAnimator {
    requestFrames;
    lightsOn;
    plans = new Map();
    switchOffs = new Map();
    flickers = new Map();
    /** Pending idle flicker timers of lit glass neon boxes. */
    flickerTimers = new Map();
    /** The light mode each box was last drawn with: a switch from none (or another mode) to a lit mode starts a sequence. */
    knownModes = new Map();
    knownColours = new Map();
    /** `requestFrames` starts the surface's frame loop (a flicker event began between frames). */
    constructor(requestFrames, lightsOn) {
        this.requestFrames = requestFrames;
        this.lightsOn = lightsOn;
        document.addEventListener("visibilitychange", () => this.resumeOrPauseFlickers());
    }
    /**
     * Notes a box's light mode before it is drawn and starts its switch-on if the box just became lit (or is seen for
     * the first time, as on page load). `stagger` spreads boxes that switch on together.
     */
    noteLightMode(boxId, mode, colour, stagger) {
        const before = this.knownModes.get(boxId);
        this.knownModes.set(boxId, mode);
        this.knownColours.set(boxId, colour);
        if (mode !== "neon")
            this.stopFlickers(boxId);
        if (mode === "none") {
            this.plans.delete(boxId);
            this.switchOffs.delete(boxId);
            return;
        }
        if (!this.lightsOn || prefersReducedMotion?.matches)
            return;
        if (before !== mode) {
            this.plans.set(boxId, planSwitchOn(mode, colour, stagger ? pickBetween(0, 450) : pickBetween(0, 60)));
            return;
        }
        this.scheduleIdleFlicker(boxId);
    }
    /**
     * Turns every lit box on (the switch-on sequence) or off (the switch-off), staggered. Under reduced motion the
     * change is immediate: the caller repaints.
     */
    switchAllLights(on) {
        if (on === this.lightsOn)
            return;
        this.lightsOn = on;
        const animate = !prefersReducedMotion?.matches;
        for (const [id, mode] of this.knownModes) {
            this.stopFlickers(id);
            this.plans.delete(id);
            this.switchOffs.delete(id);
            if (mode === "none" || !animate)
                continue;
            const colour = this.knownColours.get(id) ?? "#ffffff", delay = pickBetween(0, on ? 300 : 160);
            if (on)
                this.plans.set(id, planSwitchOn(mode, colour, delay));
            else
                this.switchOffs.set(id, planSwitchOff(mode, colour, delay));
        }
        this.requestFrames();
    }
    /** Every box that has a light (for a repaint when lights switch without animation). */
    listLitBoxes() {
        return [...this.knownModes].filter(([, mode]) => mode !== "none").map(([id]) => id);
    }
    forgetBox(boxId) {
        this.plans.delete(boxId);
        this.switchOffs.delete(boxId);
        this.stopFlickers(boxId);
        this.knownModes.delete(boxId);
        this.knownColours.delete(boxId);
    }
    /** The box's light at `now`: fully lit unless it is switching on or off, flickering, or the lights are off. */
    measureLightState(boxId, now) {
        const off = this.switchOffs.get(boxId);
        if (off)
            return { ...SWITCHED_OFF, level: measureSwitchOffLevel(off, now) };
        if (!this.lightsOn)
            return SWITCHED_OFF;
        const plan = this.plans.get(boxId);
        if (plan && (!plan.anchored || now < plan.endMs))
            return measurePlannedState(plan, now);
        const flicker = this.flickers.get(boxId);
        return flicker ? { ...FULLY_LIT, level: measureFlickerLevel(flicker, now) } : FULLY_LIT;
    }
    /**
     * Boxes switching on or flickering at `now`, plus those that finished since the last call (they need one last,
     * full draw). Called once per animation frame; new plans and events start their clock at the first call.
     */
    listAnimatingBoxes(now) {
        const ids = [...new Set([...this.plans.keys(), ...this.flickers.keys(), ...this.switchOffs.keys()])];
        for (const [id, off] of this.switchOffs) {
            if (!off.anchored)
                anchorAtFrame(off, now);
            else if (now >= off.endMs)
                this.switchOffs.delete(id);
        }
        for (const [id, plan] of this.plans) {
            if (!plan.anchored)
                anchorAtFrame(plan, now);
            else if (now >= plan.endMs) {
                this.plans.delete(id);
                this.scheduleIdleFlicker(id);
            }
        }
        for (const [id, event] of this.flickers) {
            if (!event.anchored)
                anchorAtFrame(event, now);
            else if (now >= event.endMs) {
                this.flickers.delete(id);
                this.scheduleIdleFlicker(id);
            }
        }
        return ids;
    }
    hasAnimatingBoxes() {
        return this.plans.size > 0 || this.flickers.size > 0 || this.switchOffs.size > 0;
    }
    /** A lit, visible glass neon box gets its next flicker in 5–15 s (no flicker under reduced motion). */
    scheduleIdleFlicker(boxId) {
        if (this.knownModes.get(boxId) !== "neon" || this.flickerTimers.has(boxId) || this.plans.has(boxId) || this.flickers.has(boxId))
            return;
        if (!this.lightsOn || prefersReducedMotion?.matches || document.hidden)
            return;
        const timer = window.setTimeout(() => {
            this.flickerTimers.delete(boxId);
            if (document.hidden || !this.lightsOn || this.knownModes.get(boxId) !== "neon")
                return;
            this.flickers.set(boxId, planFlickerEvent(this.knownColours.get(boxId) ?? "#ffffff"));
            this.requestFrames();
        }, pickBetween(...IDLE_FLICKER_GAP_MS));
        this.flickerTimers.set(boxId, timer);
    }
    stopFlickers(boxId) {
        clearTimeout(this.flickerTimers.get(boxId));
        this.flickerTimers.delete(boxId);
        this.flickers.delete(boxId);
    }
    /** Hidden tab: no timers. Visible again: every lit glass neon box schedules its next flicker. */
    resumeOrPauseFlickers() {
        if (document.hidden) {
            for (const timer of this.flickerTimers.values())
                clearTimeout(timer);
            this.flickerTimers.clear();
            return;
        }
        for (const id of this.knownModes.keys())
            this.scheduleIdleFlicker(id);
    }
}
