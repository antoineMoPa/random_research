// WebGL2 host for the surface shader: one fullscreen triangle, drawn once for the backdrop and once per text box,
// each box with its own distance-field texture (RGBA16F, device px): R the signed distance, positive inside its
// letters; G the distance to the letters' centre line (glass neon), or the distance outside LED flex's acrylic plate;
// B glass neon's electrode field (distance along the tube from a free end) and A the distance to its support clips.
// G, B and A are far where unused.
import { isClearNeonColour, LIGHT_MODE_CODE, VIEW_DISTANCE_MM } from "../light.js";
import { LAYER_PROFILES, LAYER_SHADER_INDEX, parseHexColor } from "../materials.js";
import { FRAGMENT_SHADER, MAX_LAYERS, VERTEX_SHADER } from "./shader.js";
import { SignRenderer } from "./sign-renderer.js";
/** The G channel where there is no centre line nearby. */
const FAR_FROM_AXIS = 1e4;
function compileShader(gl, type, source) {
    const s = gl.createShader(type);
    gl.shaderSource(s, source);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
        throw new Error(gl.getShaderInfoLog(s) ?? "shader compile failed");
    return s;
}
export class SurfaceRenderer {
    canvas;
    gl;
    program;
    loc = new Map();
    signs = null;
    constructor(canvas) {
        this.canvas = canvas;
        const gl = canvas.getContext("webgl2", { antialias: false, preserveDrawingBuffer: true });
        if (!gl)
            throw new Error("WebGL2 is not available");
        this.gl = gl;
        const program = gl.createProgram();
        gl.attachShader(program, compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER));
        gl.attachShader(program, compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER));
        gl.linkProgram(program);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS))
            throw new Error(gl.getProgramInfoLog(program) ?? "link failed");
        this.program = program;
        const buffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
        const aPos = gl.getAttribLocation(program, "aPos");
        gl.enableVertexAttribArray(aPos);
        gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);
    }
    findUniform(name) {
        if (!this.loc.has(name))
            this.loc.set(name, this.gl.getUniformLocation(this.program, name));
        return this.loc.get(name);
    }
    /** A distance-field texture of `width` × `height` texels, everything far outside the letters and their centre line. */
    createSdfTexture(width, height) {
        const gl = this.gl, texture = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, texture);
        for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
            gl.texParameteri(gl.TEXTURE_2D, k, v);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        const empty = new Float32Array(width * height * 4).fill(FAR_FROM_AXIS);
        for (let i = 0; i < empty.length; i += 4)
            empty[i] = -1e4;
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, width, height, 0, gl.RGBA, gl.FLOAT, empty);
        return texture;
    }
    deleteSdfTexture(texture) {
        this.gl.deleteTexture(texture);
    }
    /** Replaces a texel window of a distance field and, if given, of its other channels (values in device px). */
    updateSdfTexture(texture, sdf, extras, x, y, width, height) {
        const gl = this.gl, data = new Float32Array(sdf.length * 4);
        const { axis, ends, clips } = extras instanceof Float32Array ? { axis: extras, ends: null, clips: null } : extras ?? { axis: null, ends: null, clips: null };
        for (let i = 0; i < sdf.length; i++) {
            data[4 * i] = sdf[i];
            data[4 * i + 1] = axis ? Math.min(FAR_FROM_AXIS, axis[i]) : FAR_FROM_AXIS;
            data[4 * i + 2] = ends ? Math.min(FAR_FROM_AXIS, ends[i]) : FAR_FROM_AXIS;
            data[4 * i + 3] = clips ? Math.min(FAR_FROM_AXIS, clips[i]) : FAR_FROM_AXIS;
        }
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, width, height, gl.RGBA, gl.FLOAT, data);
    }
    /** Redraws `area` (device px): the backdrop, then every box pass over it. The rest of the canvas keeps its pixels. */
    drawSurfaceArea(look, passes, area, withBackdrop = true) {
        const gl = this.gl, u = (n) => this.findUniform(n);
        gl.viewport(0, 0, this.canvas.width, this.canvas.height);
        gl.enable(gl.SCISSOR_TEST);
        gl.scissor(Math.floor(area.x0), Math.floor(this.canvas.height - area.y1), Math.ceil(area.x1 - area.x0) + 1, Math.ceil(area.y1 - area.y0) + 1);
        gl.useProgram(this.program);
        gl.uniform2f(u("uResolution"), this.canvas.width, this.canvas.height);
        gl.uniform1f(u("uK"), look.pxPerMm);
        gl.uniform2f(u("uViewOrigin"), look.viewOrigin?.x ?? 0, look.viewOrigin?.y ?? 0);
        gl.uniform3fv(u("uBackdropColor"), parseHexColor(look.backdropColor));
        gl.uniform2f(u("uToLight"), look.toLight.x, look.toLight.y);
        gl.uniform1i(u("uSdf"), 0);
        gl.activeTexture(gl.TEXTURE0);
        gl.disable(gl.BLEND);
        gl.uniform1i(u("uLayerCount"), 0);
        if (withBackdrop)
            gl.drawArrays(gl.TRIANGLES, 0, 3);
        else {
            gl.clearColor(0, 0, 0, 0);
            gl.clear(gl.COLOR_BUFFER_BIT);
        }
        gl.enable(gl.BLEND);
        gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        for (const pass of passes) {
            if (pass.sign)
                this.drawSignBoxPass(pass.sign, look);
            else
                this.drawBoxPass(pass, withBackdrop);
        }
        gl.disable(gl.BLEND);
    }
    /**
     * On screen, a lit pass (neon, LED flex, backlight) is premultiplied and its light adds to what is under it, so
     * overlapping glows sum. A transparent export keeps straight alpha: a PNG cannot hold added light.
     */
    drawBoxPass(pass, onBackdrop) {
        const gl = this.gl, u = (n) => this.findUniform(n);
        const additive = onBackdrop && !!pass.light && pass.light.mode !== "none";
        if (additive)
            gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        else
            gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        gl.uniform1i(u("uLightAdditive"), additive ? 1 : 0);
        const layers = pass.layers.slice(-MAX_LAYERS);
        const pad = (xs, fill) => [...xs, ...Array(MAX_LAYERS - xs.length).fill(fill)];
        const profile = (l) => LAYER_PROFILES[l.kind];
        gl.bindTexture(gl.TEXTURE_2D, pass.texture);
        gl.uniform2f(u("uSdfOrigin"), pass.placement.originX, pass.placement.originY);
        gl.uniform2f(u("uSdfSize"), pass.placement.spanX, pass.placement.spanY);
        gl.uniform1i(u("uLayerCount"), layers.length);
        gl.uniform1iv(u("uLayerKind"), pad(layers.map((l) => LAYER_SHADER_INDEX[l.kind]), 0));
        gl.uniform3fv(u("uLayerColor"), pad(layers.map((l) => parseHexColor(l.color)), [0, 0, 0]).flat());
        gl.uniform1fv(u("uLayerOffset"), pad(layers.map((l) => l.offsetMm), 0));
        gl.uniform4fv(u("uLayerShape"), pad(layers.map((l) => { const p = profile(l); return [p.thicknessMm, p.rollMm, p.puff, p.edgeSoftMm]; }), [0, 1, 0, 0.1]).flat());
        gl.uniform4fv(u("uLayerShape2"), pad(layers.map((l) => { const p = profile(l); return [p.fuzzMm, p.wobbleMm, p.wobbleWavelengthMm, 0]; }), [0, 0, 1, 0]).flat());
        gl.uniform1fv(u("uLayerSheen"), pad(layers.map((l) => profile(l).sheen), 0));
        gl.uniform1f(u("uMaxOutsetMm"), Math.max(0, ...layers.map((l) => l.offsetMm)));
        gl.uniform1i(u("uMainLayer"), pass.mainLayer);
        const r = pass.plateRect;
        gl.uniform1i(u("uRectLayer"), r ? layers.findIndex((l) => l.rectangle) : -1);
        gl.uniform4f(u("uRect"), r ? (r.x0 + r.x1) / 2 : 0, r ? (r.y0 + r.y1) / 2 : 0, r ? (r.x1 - r.x0) / 2 : 0, r ? (r.y1 - r.y0) / 2 : 0);
        gl.uniform1f(u("uRectRadius"), r?.radius ?? 0);
        gl.uniform1i(u("uReversed"), pass.reversed ? 1 : 0);
        gl.uniform1i(u("uWoodCut"), pass.woodCut ?? 1);
        gl.uniform2f(u("uWoodOrigin"), pass.wood?.x ?? 0, pass.wood?.y ?? 0);
        gl.uniform1f(u("uWoodSeed"), pass.wood?.seed ?? 0);
        const light = pass.light;
        gl.uniform1i(u("uLightMode"), light ? LIGHT_MODE_CODE[light.mode] : 0);
        gl.uniform1f(u("uGlowMm"), light?.glowMm ?? 0);
        gl.uniform1f(u("uGlowReachMm"), light?.reachMm ?? 0);
        gl.uniform1f(u("uTubeMm"), light?.tubeMm ?? 0);
        gl.uniform1f(u("uDepthMm"), light?.depthMm ?? 0);
        gl.uniform1f(u("uStandoffMm"), light?.standoffMm ?? 0);
        gl.uniform1f(u("uViewDistMm"), VIEW_DISTANCE_MM);
        gl.uniform1i(u("uPlateInAxis"), pass.plateInAxisChannel ? 1 : 0);
        const on = pass.switchOn;
        gl.uniform1f(u("uLightLevel"), on?.level ?? 1);
        gl.uniform3f(u("uWarmUp"), on?.warmFromX ?? 0, on?.warmToX ?? 1, on?.warm ?? 1);
        gl.uniform1i(u("uClearTube"), light?.mode === "neon" && isClearNeonColour(layers[pass.mainLayer]?.color ?? "#000000") ? 1 : 0);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    /** A sign pass, straight alpha, with the sign programs; the surface program is bound again after it. */
    drawSignBoxPass(sign, look) {
        const gl = this.gl;
        gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        this.signs ??= new SignRenderer(gl);
        this.signs.drawSignPass(sign, look.toLight);
        gl.useProgram(this.program);
    }
    /** Blocks until the GPU has finished (for timing only). */
    waitForGpu() {
        this.gl.readPixels(0, 0, 1, 1, this.gl.RGBA, this.gl.UNSIGNED_BYTE, new Uint8Array(4));
    }
}
