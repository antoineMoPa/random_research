// The view camera: zoom and pan over the scene. World coordinates are the CSS px of the unzoomed view (box centres sit
// at fx · innerWidth, fy · innerHeight); screen = world · zoom + offset. Pinch, Ctrl + wheel or a mouse wheel zoom at
// the cursor, a two-finger trackpad scroll pans, a middle-button drag pans. While a gesture runs the canvas is only
// CSS-transformed (cheap preview); once it settles the surface renders again at the new zoom, sharp.
export const MIN_ZOOM = 0.25;
export const MAX_ZOOM = 6;
/** Re-render this long after the last wheel / gesture event. */
const SETTLE_MS = 120;
export function createCamera() {
    return { zoom: 1, x: 0, y: 0 };
}
export function convertWorldToScreen(camera, x, y) {
    return { x: x * camera.zoom + camera.x, y: y * camera.zoom + camera.y };
}
export function convertScreenToWorld(camera, x, y) {
    return { x: (x - camera.x) / camera.zoom, y: (y - camera.y) / camera.zoom };
}
/** The camera zoomed by `factor` around a screen point, which stays under the cursor. */
export function zoomCameraAt(camera, factor, sx, sy) {
    const zoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, camera.zoom * factor));
    const k = zoom / camera.zoom;
    return { zoom, x: sx - (sx - camera.x) * k, y: sy - (sy - camera.y) * k };
}
/** A mouse wheel notch (not a trackpad scroll): line / page deltas, or Chrome's legacy 120-step wheelDelta. */
function isMouseWheel(e) {
    if (e.deltaMode !== 0)
        return true;
    const legacy = e.wheelDeltaY;
    return e.deltaX === 0 && !!legacy && legacy % 120 === 0;
}
/**
 * Wires zoom and pan gestures on the window. `getRendered()` is the camera the canvas was last drawn with;
 * `onPreview(camera)` shows a pending camera cheaply, `onSettle(camera)` renders it for real.
 */
export function attachCameraGestures(surfaceEl, hooks) {
    let pending = null;
    let settleTimer = 0;
    const current = () => pending ?? hooks.getRendered();
    function moveCameraTo(camera) {
        pending = camera;
        hooks.onPreview(camera);
        clearTimeout(settleTimer);
        settleTimer = window.setTimeout(settleCamera, SETTLE_MS);
    }
    function settleCamera() {
        clearTimeout(settleTimer);
        if (!pending)
            return;
        const camera = pending;
        pending = null;
        hooks.onSettle(camera);
    }
    const isOverUi = (target) => target instanceof Element && !!target.closest(".rail, .popover");
    window.addEventListener("wheel", (e) => {
        if (isOverUi(e.target))
            return;
        e.preventDefault();
        const cam = current();
        if (e.ctrlKey) // trackpad pinch (Chrome, Firefox) or Ctrl + wheel
            return moveCameraTo(zoomCameraAt(cam, Math.exp(-e.deltaY * 0.01), e.clientX, e.clientY));
        if (isMouseWheel(e)) {
            const px = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaMode === 2 ? e.deltaY * innerHeight : e.deltaY;
            return moveCameraTo(zoomCameraAt(cam, Math.exp(-Math.max(-200, Math.min(200, px)) * 0.0015), e.clientX, e.clientY));
        }
        moveCameraTo({ ...cam, x: cam.x - e.deltaX, y: cam.y - e.deltaY });
    }, { passive: false });
    // Safari's trackpad pinch: gesture events with a cumulative scale, no ctrl + wheel.
    let gesture = null;
    window.addEventListener("gesturestart", (e) => { e.preventDefault(); gesture = { camera: current(), x: e.clientX, y: e.clientY }; });
    window.addEventListener("gesturechange", (e) => {
        e.preventDefault();
        if (gesture)
            moveCameraTo(zoomCameraAt(gesture.camera, e.scale, gesture.x, gesture.y));
    });
    window.addEventListener("gestureend", (e) => { e.preventDefault(); gesture = null; });
    // Middle-button drag pans. Captured on the window so the editor never sees it.
    window.addEventListener("pointerdown", (e) => {
        if (e.button !== 1 || isOverUi(e.target))
            return;
        e.preventDefault();
        e.stopImmediatePropagation();
        const start = current(), sx = e.clientX, sy = e.clientY;
        document.body.classList.add("panning");
        const move = (m) => moveCameraTo({ ...start, x: start.x + m.clientX - sx, y: start.y + m.clientY - sy });
        const up = () => {
            window.removeEventListener("pointermove", move, true);
            window.removeEventListener("pointerup", up, true);
            document.body.classList.remove("panning");
            settleCamera();
        };
        window.addEventListener("pointermove", move, true);
        window.addEventListener("pointerup", up, true);
    }, true);
    // No autoscroll circle on middle click.
    surfaceEl.addEventListener("mousedown", (e) => { if (e.button === 1)
        e.preventDefault(); });
    return { moveCameraTo, settleCamera };
}
