// Material Type: a fullscreen surface of text boxes cut from brick, wood or metal. Typing edits the selected
// box; the right rail sets its font, size, material and back plate, and adds boxes. Click a box to select it, click
// empty space to deselect (an empty box disappears then), drag the frame's edge to move it, a corner to scale it.
// Pinch / mouse wheel zooms at the cursor, two-finger scroll or middle-drag pans (camera.js).
import { attachCameraGestures, convertScreenToWorld, createCamera } from "./camera.js";
import { parseHexColor } from "./materials.js";
import { growRect } from "./dirty.js";
import { attachSurfaceEditor } from "./editor.js";
import { createTextBox, findFontById, loadScene, saveScene } from "./scene.js";
import { SwatchRenderer } from "./gl/swatches.js";
import { TypeSurface } from "./surface.js";
import { mountSelectionFrame } from "./ui/frame.js";
import { mountRail } from "./ui/rail.js";
const scene = loadScene();
const surfaceEl = document.querySelector("#surface");
const uiEl = document.querySelector("#ui");
const surface = new TypeSurface(scene, document.querySelector("#surface-canvas"), surfaceEl);
let active = scene.boxes[scene.boxes.length - 1] ?? null;
/** A box drag is in progress: keep the caret hidden. */
let moving = false;
let ready = false;
const swatches = new SwatchRenderer();
const textEdits = new Set();
const wholeRenders = new Set();
let frameRequest = 0;
let saveTimer = 0;
const editor = attachSurfaceEditor(surfaceEl, {
    onTextChange: () => {
        if (!active)
            return;
        active.text = editor.input.value;
        textEdits.add(active);
        scheduleRender();
    },
    onSelectionChange: showSelection,
    getLayout: () => (active ? surface.findLayout(active.id) : null),
    claimPointerDown: (e) => {
        rail.closePopover();
        const hit = surface.findBoxAt(e.clientX, e.clientY);
        // Lights on/off: a click on empty backdrop with nothing selected toggles them; with a box selected it only deselects.
        if (!hit) {
            if (active)
                selectBox(null);
            else
                toggleSceneLights();
            return false;
        }
        if (hit !== active)
            selectBox(hit);
        return true;
    },
    onBoxDrag: (dx, dy, done) => {
        document.body.classList.toggle("dragging", !done);
        if (!done) {
            moving = true;
            editor.showCaretAndSelection(null, "");
            frame.previewFrameMove(dx, dy);
            return;
        }
        moving = false;
        changeActiveBox((b) => moveBoxByScreenDelta(b, dx, dy));
    },
});
const frame = mountSelectionFrame(uiEl, {
    onMoveEnd: (dx, dy) => changeActiveBox((b) => moveBoxByScreenDelta(b, dx, dy)),
    onScaleEnd: (factor) => changeActiveBox((b) => { b.sizeMm = Math.max(10, Math.min(220, Math.round(b.sizeMm * factor))); }),
});
/** Moves a box by a screen-px drag: world moves are smaller when zoomed in. */
function moveBoxByScreenDelta(box, dx, dy) {
    const zoom = surface.camera.zoom;
    box.fx += dx / (innerWidth * zoom);
    box.fy += dy / (innerHeight * zoom);
}
const zoomBadge = Object.assign(document.createElement("button"), { className: "zoom-badge", title: "Reset zoom" });
zoomBadge.hidden = true;
uiEl.append(zoomBadge);
zoomBadge.addEventListener("click", () => { cameraGestures.moveCameraTo(createCamera()); cameraGestures.settleCamera(); });
function showZoomBadge(camera) {
    const isHome = Math.abs(camera.zoom - 1) < 0.005 && Math.abs(camera.x) < 0.5 && Math.abs(camera.y) < 0.5;
    zoomBadge.hidden = isHome;
    zoomBadge.textContent = `${Math.round(camera.zoom * 100)}%`;
}
/** While a zoom / pan gesture runs: the boxes' last render, CSS-scaled over a backdrop the GL canvas draws live. */
let lettersPreview = null;
let backdropFrame = 0;
const cameraGestures = attachCameraGestures(surfaceEl, {
    getRendered: () => surface.camera,
    onPreview: (camera) => {
        if (!ready)
            return;
        if (!lettersPreview) {
            lettersPreview = surface.snapshotLetters();
            lettersPreview.className = "letters-preview";
            surfaceEl.querySelector("#surface-canvas").after(lettersPreview);
            document.body.classList.add("zooming");
        }
        const from = surface.camera, s = camera.zoom / from.zoom;
        lettersPreview.style.transform = `translate(${camera.x - from.x * s}px, ${camera.y - from.y * s}px) scale(${s})`;
        cancelAnimationFrame(backdropFrame);
        backdropFrame = requestAnimationFrame(() => surface.drawBackdropThrough(camera));
        showZoomBadge(camera);
    },
    onSettle: (camera) => {
        cancelAnimationFrame(backdropFrame);
        if (ready)
            surface.applyCamera(camera);
        else
            surface.camera = camera;
        lettersPreview?.remove();
        lettersPreview = null;
        document.body.classList.remove("zooming");
        showZoomBadge(camera);
        showSelection();
    },
});
/** Tells the CSS whether the backdrop is light, so the selection frame stays visible on it. */
function markBackdropTone() {
    const [r, g, b] = parseHexColor(scene.backdropColor);
    document.body.classList.toggle("light-backdrop", 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.5);
    surfaceEl.style.background = scene.backdropColor;
}
markBackdropTone();
const rail = mountRail(uiEl, {
    onAddBox: () => { const spot = findFreeSpot(); placeNewBox(spot.x, spot.y, spot.sizeMm); },
    onBoxChange: changeActiveBox,
    renderSwatch: (kind, color) => swatches.renderSwatch(kind, color, scene.backdropColor),
    getBackdropColor: () => scene.backdropColor,
    onBackdropChange: (color) => {
        scene.backdropColor = color;
        markBackdropTone();
        saveScene(scene);
        surface.rebuildEverything();
        rail.showBoxSettings(active);
        showSelection();
    },
    onExport: (transparent) => {
        surface.exportPng(transparent).then((blob) => {
            if (!blob)
                return;
            const link = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "material-type.png" });
            link.click();
            setTimeout(() => URL.revokeObjectURL(link.href), 1000);
        });
    },
});
/** Turns every light in the scene off or on (animated, see light-animation.ts) and saves it. */
function toggleSceneLights() {
    scene.lightsOn = !(scene.lightsOn ?? true);
    saveScene(scene);
    surface.switchAllLights(scene.lightsOn);
}
/** Applies a settings change to the selected box and re-renders it once its font is loaded. */
function changeActiveBox(change) {
    const box = active;
    if (!box)
        return;
    change(box);
    rail.showBoxSettings(box);
    loadBoxFont(box).then(() => { wholeRenders.add(box); scheduleRender(); });
}
function loadBoxFont(box) {
    const font = findFontById(box.fontId);
    return document.fonts.load(`${font.weight} 100px "${font.family}"`);
}
function scheduleRender() {
    cancelAnimationFrame(frameRequest);
    frameRequest = requestAnimationFrame(renderPendingChanges);
}
function renderPendingChanges() {
    if (!ready)
        return;
    for (const box of wholeRenders)
        if (scene.boxes.includes(box))
            surface.renderWholeBox(box);
    for (const box of textEdits)
        if (!wholeRenders.has(box) && scene.boxes.includes(box))
            surface.renderTextEdit(box);
    wholeRenders.clear();
    textEdits.clear();
    showSelection();
    clearTimeout(saveTimer);
    saveTimer = window.setTimeout(() => saveScene(scene), 300);
}
function showSelection() {
    if (moving)
        return;
    const layout = active ? surface.findLayout(active.id) : null;
    const caretColor = active ? (active.contour.kind === "none" ? active.color : active.contour.color) : "#fff";
    editor.showCaretAndSelection(layout, caretColor);
    const ink = active ? surface.measureBoxInk(active.id) : null;
    frame.showFrameAround(ink ? growRect(ink, 8) : null);
}
/** Selects a box (or none): the editor edits its text and the rail shows its settings. An empty box left behind goes away. */
function selectBox(box) {
    const previous = active;
    active = box;
    if (previous && previous !== box && !previous.text.trim()) {
        scene.boxes.splice(scene.boxes.indexOf(previous), 1);
        surface.removeBox(previous.id);
        saveScene(scene);
    }
    if (box)
        editor.replaceEditedText(box.text);
    else
        editor.input.blur();
    rail.showBoxSettings(box);
    showSelection();
}
/** A new box centred at screen (x, y) CSS px, styled like the selected one, `sizeMm` tall. */
function placeNewBox(x, y, sizeMm) {
    const world = convertScreenToWorld(surface.camera, x, y);
    const box = createTextBox(world.x / innerWidth, world.y / innerHeight, active ?? undefined);
    box.sizeMm = sizeMm;
    scene.boxes.push(box);
    selectBox(box);
    surface.renderWholeBox(box);
    showSelection();
}
/**
 * Where a new box fits without touching the others, and at what size: below the selected box if there is room, else
 * the first free spot of a grid read top to bottom, centre column first. When nothing is free at the selected box's
 * size, smaller sizes are tried; the screen centre is the last resort.
 */
function findFreeSpot() {
    const baseMm = active?.sizeMm ?? 60;
    const below = active ? surface.measureBoxInk(active.id) : null;
    const inks = scene.boxes.flatMap((b) => { const ink = surface.measureBoxInk(b.id); return ink && b.text.trim() ? [ink] : []; });
    for (const scale of [1, 0.75, 0.55, 0.4]) {
        const sizeMm = Math.round(baseMm * scale), cap = sizeMm * surface.cssPxPerMm;
        const halfW = Math.min(innerWidth * 0.3, cap * 2.5), halfH = cap * 0.75, gap = cap * 0.35;
        const taken = inks.map((ink) => growRect(ink, gap));
        const fits = (x, y) => {
            const r = { x0: x - halfW, y0: y - halfH, x1: x + halfW, y1: y + halfH };
            return r.y0 >= 12 && r.y1 <= innerHeight - 12 && !taken.some((t) => r.x0 < t.x1 && t.x0 < r.x1 && r.y0 < t.y1 && t.y0 < r.y1);
        };
        const candidates = [];
        if (below)
            candidates.push({ x: (below.x0 + below.x1) / 2, y: below.y1 + gap + halfH });
        for (let fy = 0.1; fy <= 0.92; fy += 0.04)
            for (const fx of [0.5, 0.28, 0.72])
                candidates.push({ x: fx * innerWidth, y: fy * innerHeight });
        const spot = candidates.find((c) => fits(c.x, c.y));
        if (spot)
            return { ...spot, sizeMm };
    }
    return { x: innerWidth / 2, y: innerHeight / 2, sizeMm: baseMm };
}
addEventListener("resize", () => { if (ready) {
    surface.rebuildEverything();
    showSelection();
} });
Promise.all(scene.boxes.map(loadBoxFont)).then(() => {
    ready = true;
    surface.rebuildEverything();
    if (active)
        editor.replaceEditedText(active.text);
    rail.showBoxSettings(active);
    showSelection();
});
