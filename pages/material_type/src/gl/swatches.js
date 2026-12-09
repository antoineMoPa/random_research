// Swatch images for the UI, rendered by the surface shader itself: a rounded square tile of one material on the
// backdrop, in an offscreen WebGL canvas. Light materials show a glowing wave of strip or tube instead. Cached per
// material, colour and backdrop.
import { measureLightLook } from "../light.js";
import { isLightMaterial, isSignMaterial } from "../materials.js";
import { blurDistanceField, computeSignedDistance, computeSkeletonDistanceField } from "../mask.js";
import { SurfaceRenderer } from "./renderer.js";
import { describeSignSwatchPass, isSignSwatchFontReady, loadSignSwatchFont } from "./sign-swatches.js";
const SIZE = 144;
const INSET = 12;
const RADIUS = 22;
/** Device px per mm per material: enough to show a few bricks or a few rings. */
function choosePxPerMm(kind) {
    return kind === "brick" ? 2.6 : kind === "glass" || kind === "mirror" ? 2.2 : 3.2;
}
/** Signed distance (px, positive inside) of a rounded square filling the swatch. */
function computeRoundedSquareField() {
    const data = new Float32Array(SIZE * SIZE), half = SIZE / 2 - INSET - RADIUS;
    for (let y = 0; y < SIZE; y++) {
        for (let x = 0; x < SIZE; x++) {
            const qx = Math.abs(x + 0.5 - SIZE / 2) - half, qy = Math.abs(y + 0.5 - SIZE / 2) - half;
            const outside = Math.hypot(Math.max(qx, 0), Math.max(qy, 0)), inside = Math.min(Math.max(qx, qy), 0);
            data[y * SIZE + x] = -(outside + inside - RADIUS);
        }
    }
    return data;
}
/** A wave stroke as coverage: its field and centre-line field for light swatches. */
function computeLightWaveFields() {
    const canvas = Object.assign(document.createElement("canvas"), { width: SIZE, height: SIZE });
    const g = canvas.getContext("2d", { willReadFrequently: true });
    g.strokeStyle = "#fff";
    g.lineWidth = 15;
    g.lineCap = "round";
    g.beginPath();
    g.moveTo(SIZE * 0.24, SIZE * 0.58);
    g.bezierCurveTo(SIZE * 0.4, SIZE * 0.18, SIZE * 0.6, SIZE * 0.82, SIZE * 0.76, SIZE * 0.42);
    g.stroke();
    const rgba = g.getImageData(0, 0, SIZE, SIZE).data;
    const coverage = { width: SIZE, height: SIZE, data: new Float32Array(SIZE * SIZE) };
    for (let i = 0; i < SIZE * SIZE; i++)
        coverage.data[i] = rgba[i * 4 + 3] / 255;
    const sdf = blurDistanceField(computeSignedDistance(coverage));
    return { sdf: sdf.data, axis: computeSkeletonDistanceField(sdf).data };
}
/** Letter height the light swatches pretend to have: it sets their glow and tube sizes. */
const LIGHT_SWATCH_CAP_MM = 14;
export class SwatchRenderer {
    canvas = Object.assign(document.createElement("canvas"), { width: SIZE, height: SIZE });
    renderer = new SurfaceRenderer(this.canvas);
    texture;
    waveTexture;
    signTexture;
    cache = new Map();
    constructor() {
        this.texture = this.renderer.createSdfTexture(SIZE, SIZE);
        this.renderer.updateSdfTexture(this.texture, computeRoundedSquareField(), null, 0, 0, SIZE, SIZE);
        this.waveTexture = this.renderer.createSdfTexture(SIZE, SIZE);
        const wave = computeLightWaveFields();
        this.renderer.updateSdfTexture(this.waveTexture, wave.sdf, wave.axis, 0, 0, SIZE, SIZE);
        this.signTexture = this.renderer.createSdfTexture(SIZE, SIZE);
        void loadSignSwatchFont();
    }
    /** A data URL of `kind` in `color` on the backdrop. */
    renderSwatch(kind, color, backdropColor) {
        const key = [kind, color, backdropColor].join("|");
        let url = this.cache.get(key);
        if (url)
            return url;
        const a = (235 * Math.PI) / 180, lit = isLightMaterial(kind);
        if (isSignMaterial(kind)) {
            this.renderer.drawSurfaceArea({ backdropColor, pxPerMm: 3.2, toLight: { x: Math.cos(a), y: Math.sin(a) } }, [describeSignSwatchPass(kind, color, SIZE, INSET, this.renderer, this.signTexture)], { x0: 0, y0: 0, x1: SIZE, y1: SIZE });
            url = this.canvas.toDataURL("image/png");
            // The letterboard tile waits for its font before it is cached.
            if (kind === "departure" || isSignSwatchFontReady())
                this.cache.set(key, url);
            return url;
        }
        this.renderer.drawSurfaceArea({ backdropColor, pxPerMm: choosePxPerMm(kind), toLight: { x: Math.cos(a), y: Math.sin(a) } }, [{
                texture: lit ? this.waveTexture : this.texture, placement: { originX: 0, originY: 0, spanX: SIZE, spanY: SIZE }, layers: [{ kind, color, offsetMm: 0 }], mainLayer: 0, wood: { x: SIZE / 2, y: SIZE / 2, seed: 3 },
                light: lit ? measureLightLook(kind, LIGHT_SWATCH_CAP_MM, false, false) : undefined,
            }], { x0: 0, y0: 0, x1: SIZE, y1: SIZE });
        url = this.canvas.toDataURL("image/png");
        this.cache.set(key, url);
        return url;
    }
}
