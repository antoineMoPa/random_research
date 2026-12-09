// The rendered surface: every text box laid out, its letters' distance field computed on the CPU and uploaded to the
// box's texture, materials drawn by WebGL. Typing re-renders only the glyphs it changes; any other change re-renders
// that box's area.
import { clipRect, findChangedArea, growRect, measureLayoutInk, measureLayoutLetters, uniteRects } from "./dirty.js";
import { SurfaceRenderer } from "./gl/renderer.js";
import { layoutText } from "./layout.js";
import { GLASS_NEON_RULES, measureLightLook, needsSkeletonField } from "./light.js";
import { FULLY_LIT, LightAnimator } from "./light-animation.js";
import { blurField, computeSignedDistance, drawLayoutCoverage } from "./mask.js";
import { computeLedFlexFields } from "./led-flex.js";
import { computeTubeFields } from "./skeleton.js";
import { isSignMaterial } from "./materials.js";
import { describeDepartureHue, describeLetterColour, layoutSignText, measureDepartureGeometry, measureLetterboardGeometry, measureSignSlab, packDeparturePixels } from "./signs.js";
import { createCamera } from "./camera.js";
import { findFontById, measureBoxGlowReachMm, measureOutsetMm, measureSlabMarginMm, stackBoxLayers, WOOD_CUTS } from "./scene.js";
/** The distance field is computed at this fraction of device resolution: it is smooth, the shader interpolates it. */
const SDF_RESOLUTION = 0.4;
/** How far (mm) the shader looks around a pixel: cast shadow offset + spread, ambient occlusion radius. */
const SHADER_REACH_MM = 4;
const CORNER_RADIUS_MM = 0.9;
const LETTER_SPACING_MM = 2;
/** Box sizes are cap heights in mm; this many mm of cap fit the viewport's "comfortable" letter height. */
const REFERENCE_CAP_MM = 60;
const PERF = new URLSearchParams(location.search).has("perf");
/** Integer texel window covering a CSS-px rect. */
function convertRectToTexels(r, scale) {
    const x = Math.floor(r.x0 * scale), y = Math.floor(r.y0 * scale);
    return { x, y, width: Math.ceil(r.x1 * scale) - x, height: Math.ceil(r.y1 * scale) - y };
}
/** How far (mm) past its letters a box pass paints: plate or slab, shadow and occlusion, or its glow. */
function measurePaintReachMm(box) {
    return Math.max(measureOutsetMm(box) + 7, measureBoxGlowReachMm(box));
}
function intersectRects(a, b) {
    return a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;
}
export class TypeSurface {
    scene;
    glCanvas;
    host;
    renderer;
    views = new Map();
    dpr = 1;
    texW = 1;
    texH = 1;
    /** Screen CSS px per mm at the current zoom (the camera's zoom is baked in). */
    cssPxPerMm = 1;
    /** Zoom and pan (camera.js): layouts and fields are computed in screen space, so zoomed text stays sharp. */
    camera = createCamera();
    /** A zoom / pan gesture is running (see snapshotLetters). */
    previewing = false;
    /** Switch-on sequences of lit boxes, and the frame loop that redraws them while any runs. */
    lights;
    lightFrame = 0;
    /** Export: draw every box fully lit, whatever its switch-on state. */
    drawFullyLit = false;
    constructor(scene, glCanvas, host) {
        this.scene = scene;
        this.glCanvas = glCanvas;
        this.host = host;
        this.renderer = new SurfaceRenderer(glCanvas);
        this.lights = new LightAnimator(() => this.startLightFrames(), scene.lightsOn ?? true);
    }
    get toLight() {
        const a = (this.scene.lightAngleDeg * Math.PI) / 180;
        return { x: Math.cos(a), y: Math.sin(a) };
    }
    describeLook() {
        return { backdropColor: this.scene.backdropColor, pxPerMm: this.cssPxPerMm * this.dpr, toLight: this.toLight, viewOrigin: { x: this.camera.x * this.dpr, y: this.camera.y * this.dpr } };
    }
    findLayout(boxId) {
        return this.views.get(boxId)?.layout ?? null;
    }
    /** The box's letters (CSS px), or a reversed box's slab, for hit testing and its selection frame. */
    measureBoxInk(boxId) {
        const view = this.views.get(boxId);
        if (!view)
            return null;
        if (isSignMaterial(view.box.material))
            return measureSignSlab(view.box.material, view.layout).slab;
        const letters = measureLayoutLetters(view.layout);
        return view.box.reversed ? growRect(letters, measureSlabMarginMm(view.box) * this.cssPxPerMm) : letters;
    }
    /** Topmost box whose letters are under a point (CSS px). */
    findBoxAt(x, y) {
        for (let i = this.scene.boxes.length - 1; i >= 0; i--) {
            const box = this.scene.boxes[i], ink = this.measureBoxInk(box.id);
            if (ink && x >= ink.x0 - 12 && x <= ink.x1 + 12 && y >= ink.y0 - 12 && y <= ink.y1 + 12)
                return box;
        }
        return null;
    }
    /** Resizes the canvases and textures to the window and renders every box again. */
    rebuildEverything() {
        this.dpr = Math.min(2, devicePixelRatio || 1);
        const w = Math.round(innerWidth * this.dpr), h = Math.round(innerHeight * this.dpr);
        this.glCanvas.width = w;
        this.glCanvas.height = h;
        this.texW = Math.ceil(w * SDF_RESOLUTION);
        this.texH = Math.ceil(h * SDF_RESOLUTION);
        this.cssPxPerMm = this.camera.zoom * Math.round(Math.min(220, Math.max(70, Math.min(innerWidth * 0.12, innerHeight * 0.2)))) / REFERENCE_CAP_MM;
        for (const view of this.views.values())
            this.renderer.deleteSdfTexture(view.texture);
        this.views.clear();
        for (const box of this.scene.boxes)
            this.computeWholeField(this.createView(box));
        // On page load every lit box switches on, staggered; a resize keeps boxes as they are.
        for (const box of this.scene.boxes)
            this.noteBoxLight(box, true);
        this.repaintArea({ x0: 0, y0: 0, x1: innerWidth, y1: innerHeight });
    }
    createView(box) {
        const view = {
            box, layout: this.layoutBox(box), drawnLayout: null, painted: null,
            texture: this.renderer.createSdfTexture(this.texW, this.texH),
        };
        this.views.set(box.id, view);
        return view;
    }
    /** Renders every box again through a new camera (zoom / pan). */
    applyCamera(camera) {
        this.camera = camera;
        this.previewing = false;
        this.rebuildEverything();
    }
    /**
     * Zoom / pan preview, step 1: the boxes alone (letters, plates, shadows) on a transparent 2D canvas, to CSS-scale
     * over a live backdrop while the gesture runs. Leaves the GL canvas showing the backdrop only.
     */
    snapshotLetters() {
        this.previewing = true;
        const full = { x0: 0, y0: 0, x1: this.glCanvas.width, y1: this.glCanvas.height };
        const passes = this.scene.boxes.flatMap((box) => { const v = this.views.get(box.id); return v ? [this.describePass(v)] : []; });
        this.renderer.drawSurfaceArea(this.describeLook(), passes, full, false);
        const out = Object.assign(document.createElement("canvas"), { width: full.x1, height: full.y1 });
        out.getContext("2d").drawImage(this.glCanvas, 0, 0);
        this.renderer.drawSurfaceArea(this.describeLook(), [], full);
        return out;
    }
    /** Zoom / pan preview, step 2: the backdrop alone, drawn live through a pending camera (one cheap full-screen pass). */
    drawBackdropThrough(camera) {
        const d = this.dpr, look = this.describeLook();
        look.pxPerMm *= camera.zoom / this.camera.zoom;
        look.viewOrigin = { x: camera.x * d, y: camera.y * d };
        this.renderer.drawSurfaceArea(look, [], { x0: 0, y0: 0, x1: this.glCanvas.width, y1: this.glCanvas.height });
    }
    /** A box's centre on screen (CSS px). */
    measureBoxCenter(box) {
        const { zoom, x, y } = this.camera;
        return { x: box.fx * innerWidth * zoom + x, y: box.fy * innerHeight * zoom + y };
    }
    layoutBox(box) {
        const font = findFontById(box.fontId), k = this.cssPxPerMm, zoom = this.camera.zoom;
        const { x: cx, y: cy } = this.measureBoxCenter(box);
        // Wrapping width comes from the unzoomed view, so zooming or panning never re-wraps the text.
        const wx = box.fx * innerWidth, marginWorld = (measureOutsetMm(box) + 10) * (k / zoom);
        const request = {
            text: box.text, family: font.family, weight: font.weight, capPx: box.sizeMm * k, letterSpacingPx: LETTER_SPACING_MM * k,
            maxWidth: zoom * Math.max(innerWidth * 0.3, 2 * Math.min(wx, innerWidth - wx) - 2 * marginWorld), centerX: cx, centerY: cy,
        };
        // Signs lay out on their own grid: rail pitch rows for the letterboard, 5×7 cells for the departure board.
        return isSignMaterial(box.material) ? layoutSignText(box.material, request) : layoutText(request);
    }
    /** Device-px rounded rectangle of a rectangular back plate, or of a reversed box's slab: the letters plus a margin. */
    measurePlateRect(view) {
        const c = view.box.contour;
        const margin = view.box.reversed ? measureSlabMarginMm(view.box) : c.kind === "plate" && c.plateShape === "rectangle" ? c.widthMm : null;
        if (margin === null)
            return null;
        const k = this.cssPxPerMm, d = this.dpr;
        const r = growRect(measureLayoutLetters(view.layout), margin * k);
        return { x0: r.x0 * d, y0: r.y0 * d, x1: r.x1 * d, y1: r.y1 * d, radius: Math.min(margin, 6) * k * d };
    }
    /** Letters plus everything the shader draws around them (CSS px). */
    measurePaintArea(view) {
        if (isSignMaterial(view.box.material)) {
            const { slab, shadowReach } = measureSignSlab(view.box.material, view.layout);
            return growRect(slab, shadowReach + 2);
        }
        const reach = measurePaintReachMm(view.box) * this.cssPxPerMm;
        return uniteRects(growRect(measureLayoutInk(view.layout), reach), growRect(measureLayoutLetters(view.layout), reach));
    }
    /** The text of a box changed: re-render only the glyphs that changed. */
    renderTextEdit(box) {
        // A rectangular plate follows the whole text block: any edit can resize it.
        // A sign's panel or board follows the whole text block too.
        if (box.reversed || isSignMaterial(box.material) || (box.contour.kind === "plate" && box.contour.plateShape === "rectangle"))
            return this.renderWholeBox(box);
        const view = this.views.get(box.id);
        if (!view)
            return this.renderWholeBox(box);
        view.layout = this.layoutBox(box);
        const changed = findChangedArea(view.drawnLayout, view.layout);
        if (!changed)
            return;
        if (!Number.isFinite(changed.x0))
            return this.renderWholeBox(box);
        this.measureRender(() => this.renderChangedGlyphs(view, changed));
        view.drawnLayout = view.layout;
        view.painted = this.measurePaintArea(view);
    }
    /** Anything but the text changed (material, size, font, position): recompute the box's field and repaint its area. */
    renderWholeBox(box) {
        const view = this.views.get(box.id) ?? this.createView(box);
        view.box = box;
        const before = view.painted;
        view.layout = this.layoutBox(box);
        this.noteBoxLight(box, false);
        this.measureRender(() => {
            this.computeWholeField(view);
            this.repaintArea(uniteRects(before, view.painted));
        });
    }
    removeBox(boxId) {
        const view = this.views.get(boxId);
        if (!view)
            return;
        this.lights.forgetBox(boxId);
        this.renderer.deleteSdfTexture(view.texture);
        this.views.delete(boxId);
        if (view.painted)
            this.repaintArea(view.painted);
    }
    /** Starts a box's switch-on if it just became lit (light-animation.ts), and the frame loop with it. */
    noteBoxLight(box, stagger) {
        const mode = measureLightLook(box.material, box.sizeMm, !!box.backlight, !!box.reversed).mode;
        this.lights.noteLightMode(box.id, mode, box.color, stagger);
        this.startLightFrames();
    }
    /** Turns every light on (switch-on sequence) or off (switch-off), or at once under reduced motion. */
    switchAllLights(on) {
        this.lights.switchAllLights(on);
        if (this.lights.hasAnimatingBoxes())
            return;
        for (const id of this.lights.listLitBoxes()) {
            const view = this.views.get(id);
            if (view?.painted)
                this.repaintArea(view.painted);
        }
    }
    /** Runs the frame loop while any box is switching on or flickering (it stops itself after). */
    startLightFrames() {
        if (this.lights.hasAnimatingBoxes() && !this.lightFrame)
            this.lightFrame = requestAnimationFrame(this.redrawSwitchingBoxes);
    }
    /** One frame of the switch-on: redraws only the boxes still switching on; stops once none is. */
    redrawSwitchingBoxes = () => {
        this.lightFrame = 0;
        const ids = this.lights.listAnimatingBoxes(performance.now());
        for (const id of ids) {
            const view = this.views.get(id);
            if (view?.painted)
                this.repaintArea(view.painted);
        }
        this.host.dataset.lightFrames = String(Number(this.host.dataset.lightFrames ?? 0) + 1);
        if (this.lights.hasAnimatingBoxes())
            this.lightFrame = requestAnimationFrame(this.redrawSwitchingBoxes);
    };
    measureRender(render) {
        const started = performance.now();
        render();
        if (PERF)
            this.renderer.waitForGpu();
        this.host.dataset.rendered = String(Number(this.host.dataset.rendered ?? 0) + 1);
        this.host.dataset.millis = (performance.now() - started).toFixed(0);
    }
    computeWholeField(view) {
        this.renderer.deleteSdfTexture(view.texture);
        view.texture = this.renderer.createSdfTexture(this.texW, this.texH);
        view.painted = this.measurePaintArea(view);
        this.computeFieldWindow(view, view.painted);
        view.drawnLayout = view.layout;
    }
    /** Computes the field for the pixels of `render` (CSS px), over the wider window it needs to be exact, and uploads the texels the shader reads. */
    computeFieldWindow(view, render) {
        // The departure board lights pixels from its own 5×7 font: it reads no distance field.
        if (view.box.material === "departure")
            return;
        const k = this.cssPxPerMm, scale = this.dpr * SDF_RESOLUTION;
        const clipped = clipRect(growRect(render, SHADER_REACH_MM * k), innerWidth, innerHeight);
        if (!clipped)
            return;
        const upload = convertRectToTexels(clipped, scale);
        upload.width = Math.min(upload.width, this.texW - upload.x);
        upload.height = Math.min(upload.height, this.texH - upload.y);
        // Exact distances out to everything the shader reads: the plate, shadow and corners, or the glow's reach.
        const reach = (measureOutsetMm(view.box) + 6.5 + 3 * CORNER_RADIUS_MM + measureBoxGlowReachMm(view.box)) * k;
        const compute = convertRectToTexels(growRect({ x0: upload.x / scale, y0: upload.y / scale, x1: (upload.x + upload.width) / scale, y1: (upload.y + upload.height) / scale }, reach), scale);
        const raw = computeSignedDistance(drawLayoutCoverage(view.layout, compute, scale));
        // Glass neon: the tube path (a pruned, corner-rounded skeleton thinned at device resolution) and its fixtures.
        const tube = needsSkeletonField(view.box.material) ? computeTubeFields(view.layout, compute, scale, this.dpr, raw, this.describeTubeRequest(view)) : null;
        // Blurring a distance field keeps straight edges in place and rounds corners, convex and concave.
        const cornerBlur = CORNER_RADIUS_MM * k * scale;
        const led = view.box.material === "ledflex" ? this.computeLedFields(view, raw, compute, scale, cornerBlur) : null;
        const sdf = led?.face ?? blurField(raw, cornerBlur, 3);
        // G, B, A: glass neon's axis, electrodes and clips, or LED flex's bridged plate (negated: distance outside it).
        const extras = tube ? { axis: tube.axis, ends: tube.ends, clips: tube.clips } : { axis: led?.plate ?? null, ends: led?.wires.jumpers ?? null, clips: led?.wires.leads ?? null }; // LED wires: B jumpers, A leads
        const axisSign = led ? -1 : 1;
        const n = upload.width * upload.height;
        const device = new Float32Array(n);
        const deviceExtras = { axis: extras.axis ? new Float32Array(n) : null, ends: extras.ends ? new Float32Array(n) : null, clips: extras.clips ? new Float32Array(n) : null };
        for (let y = 0; y < upload.height; y++) {
            const from = (y + upload.y - compute.y) * sdf.width + (upload.x - compute.x);
            for (let x = 0; x < upload.width; x++) {
                const to = y * upload.width + x;
                device[to] = sdf.data[from + x] / SDF_RESOLUTION;
                if (deviceExtras.axis)
                    deviceExtras.axis[to] = (axisSign * extras.axis.data[from + x]) / SDF_RESOLUTION;
                if (deviceExtras.ends)
                    deviceExtras.ends[to] = extras.ends.data[from + x] / SDF_RESOLUTION;
                if (deviceExtras.clips)
                    deviceExtras.clips[to] = extras.clips.data[from + x] / SDF_RESOLUTION;
            }
        }
        this.renderer.updateSdfTexture(view.texture, device, deviceExtras, upload.x, upload.y, upload.width, upload.height);
    }
    /** What the tube path needs to know about a glass neon box (CSS px). */
    describeTubeRequest(view) {
        const k = this.cssPxPerMm, box = view.box, light = measureLightLook(box.material, box.sizeMm, false, false);
        const first = view.layout.lines[0];
        return {
            tubeCssPx: light.tubeMm * k,
            capCssPx: view.layout.capPx,
            anchorCss: { x: first?.x ?? 0, y: (first?.baseline ?? 0) - view.layout.capPx * (0.5 + GLASS_NEON_RULES.clipSpacingCap / 2) },
        };
    }
    /** LED flex: the rounded strip face and, on a cut-out plate, the plate bridged between letters. */
    computeLedFields(view, raw, compute, scale, cornerBlur) {
        const box = view.box, offset = this.hasBridgedPlate(box) ? box.contour.widthMm * this.cssPxPerMm * scale : null;
        const wireScale = { cssPxPerMm: this.cssPxPerMm, plateOffsetMm: offset === null ? 0 : box.contour.widthMm }; // LED wires
        return computeLedFlexFields(raw, view.layout, compute, scale, offset, cornerBlur, wireScale);
    }
    /** LED flex on a cut-out acrylic plate: the plate (with bridges) comes from the CPU, in the G channel. */
    hasBridgedPlate(box) {
        return box.material === "ledflex" && box.contour.kind === "plate" && box.contour.plateShape !== "rectangle" && !box.reversed;
    }
    /** Typing: new field for the changed glyphs, shading around them. */
    renderChangedGlyphs(view, changed) {
        const k = this.cssPxPerMm;
        const render = clipRect(growRect(changed, measurePaintReachMm(view.box) * k), innerWidth, innerHeight);
        if (!render)
            return;
        this.computeFieldWindow(view, render);
        this.drawMaterials(render);
    }
    /** Repaints an area from the boxes' current fields. */
    repaintArea(area) {
        const clipped = clipRect(area, innerWidth, innerHeight);
        if (!clipped)
            return;
        this.drawMaterials(clipped);
    }
    drawMaterials(area) {
        // Mid zoom / pan the GL canvas shows only the live backdrop: boxes come back with the settled render.
        if (this.previewing)
            return;
        const d = this.dpr;
        const passes = [];
        for (const box of this.scene.boxes) {
            const view = this.views.get(box.id);
            if (!view?.painted || !intersectRects(view.painted, area))
                continue;
            passes.push(this.describePass(view));
        }
        this.renderer.drawSurfaceArea(this.describeLook(), passes, { x0: area.x0 * d, y0: area.y0 * d, x1: area.x1 * d, y1: area.y1 * d });
    }
    describePass(view) {
        const { layers, mainLayer } = stackBoxLayers(view.box);
        const state = this.drawFullyLit ? FULLY_LIT : this.lights.measureLightState(view.box.id, performance.now());
        const placement = { originX: 0, originY: 0, spanX: this.texW / SDF_RESOLUTION, spanY: this.texH / SDF_RESOLUTION };
        const sign = this.describeSignPass(view, placement);
        if (sign)
            return { texture: view.texture, layers, mainLayer, placement, sign };
        return {
            texture: view.texture, layers, mainLayer, plateRect: this.measurePlateRect(view), reversed: !!view.box.reversed, woodCut: WOOD_CUTS.indexOf(view.box.woodCut ?? "cathedral"),
            wood: { x: this.measureBoxCenter(view.box).x * this.dpr, y: this.measureBoxCenter(view.box).y * this.dpr, seed: view.box.id % 17 },
            light: measureLightLook(view.box.material, view.box.sizeMm, !!view.box.backlight, !!view.box.reversed),
            plateInAxisChannel: this.hasBridgedPlate(view.box),
            switchOn: state === FULLY_LIT ? undefined : this.describeSwitchOn(view, state),
            placement: { originX: 0, originY: 0, spanX: this.texW / SDF_RESOLUTION, spanY: this.texH / SDF_RESOLUTION },
        };
    }
    /** The shader's switch-on look: level, warm-up and the device-px line the warm-up front sweeps along. */
    describeSwitchOn(view, state) {
        const letters = measureLayoutLetters(view.layout), d = this.dpr;
        const [from, to] = state.warmsFromLeft ? [letters.x0, letters.x1] : [letters.x1, letters.x0];
        return { level: state.level, warm: state.warm, warmFromX: from * d, warmToX: to * d };
    }
    /** The sign pass of a letterboard or departure board box, or null for any other material. */
    describeSignPass(view, placement) {
        const box = view.box, dpr = this.dpr;
        if (box.material === "letterboard") {
            return { kind: "letterboard", texture: view.texture, placement, geometry: measureLetterboardGeometry(view.layout), colour: describeLetterColour(box.color), lit: !!box.backlight, dpr };
        }
        if (box.material === "departure") {
            const geometry = measureDepartureGeometry(view.layout);
            return { kind: "departure", geometry, pixels: packDeparturePixels(view.layout, geometry), hue: describeDepartureHue(box.color), dpr };
        }
        return null;
    }
    /**
     * A PNG of the boxes, cropped to them: on the backdrop, or alone on a transparent background (letters, plates and
     * their soft shadows). Repaints the screen afterwards.
     */
    exportPng(transparent) {
        let crop = null;
        for (const view of this.views.values())
            if (view.painted && view.box.text.trim())
                crop = uniteRects(crop, view.painted);
        const full = { x0: 0, y0: 0, x1: innerWidth, y1: innerHeight };
        const area = clipRect(crop ?? full, innerWidth, innerHeight) ?? full;
        const d = this.dpr;
        // Mid switch-on, the screen is not fully lit yet: the PNG always is.
        const switching = this.lights.hasAnimatingBoxes() || !this.lights.lightsOn;
        if (switching && !transparent) {
            this.drawFullyLit = true;
            this.drawMaterials(full);
        }
        this.drawFullyLit = switching;
        if (transparent) {
            const passes = this.scene.boxes.flatMap((box) => { const v = this.views.get(box.id); return v ? [this.describePass(v)] : []; });
            this.renderer.drawSurfaceArea(this.describeLook(), passes, { x0: 0, y0: 0, x1: this.glCanvas.width, y1: this.glCanvas.height }, false);
        }
        const out = Object.assign(document.createElement("canvas"), { width: Math.round((area.x1 - area.x0) * d), height: Math.round((area.y1 - area.y0) * d) });
        const g = out.getContext("2d");
        g.drawImage(this.glCanvas, -area.x0 * d, -area.y0 * d);
        this.drawFullyLit = false;
        if (transparent || switching)
            this.drawMaterials(full);
        return new Promise((resolve) => out.toBlob(resolve, "image/png"));
    }
}
