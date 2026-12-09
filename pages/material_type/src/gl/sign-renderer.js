// Draws sign boxes (letterboard, departure board) in the surface's GL context, with their own programs. A sign pass
// is drawn inside the surface's box-pass loop: the caller sets viewport, scissor and blending; this class keeps its
// own vertex array, and leaves texture unit 0 active.
import { packLetterboardTiles } from "../signs.js";
import { DEPARTURE_FRAGMENT_SHADER } from "./shader-departure.js";
import { LETTERBOARD_FRAGMENT_SHADER } from "./shader-letterboard.js";
const VERTEX_SHADER = `#version 300 es
in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }
`;
/** A pass for a sign box, or for anything else. */
export function isSignPass(pass) {
    const kind = pass.kind;
    return kind === "letterboard" || kind === "departure";
}
function compileSignShader(gl, type, source) {
    const s = gl.createShader(type);
    gl.shaderSource(s, source);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
        throw new Error(gl.getShaderInfoLog(s) ?? "sign shader compile failed");
    return s;
}
class SignProgram {
    gl;
    program;
    loc = new Map();
    constructor(gl, fragment) {
        this.gl = gl;
        const program = gl.createProgram();
        gl.attachShader(program, compileSignShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER));
        gl.attachShader(program, compileSignShader(gl, gl.FRAGMENT_SHADER, fragment));
        gl.bindAttribLocation(program, 0, "aPos");
        gl.linkProgram(program);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS))
            throw new Error(gl.getProgramInfoLog(program) ?? "sign link failed");
        this.program = program;
    }
    findUniform(name) {
        if (!this.loc.has(name))
            this.loc.set(name, this.gl.getUniformLocation(this.program, name));
        return this.loc.get(name);
    }
}
/** A texture for texelFetch: nearest, clamped, no mipmaps. */
function createDataTexture(gl) {
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
        gl.texParameteri(gl.TEXTURE_2D, k, v);
    return texture;
}
export class SignRenderer {
    gl;
    letterboard = null;
    departure = null;
    vertexArray;
    tileTexture;
    pixelTexture;
    constructor(gl) {
        this.gl = gl;
        this.vertexArray = gl.createVertexArray();
        gl.bindVertexArray(this.vertexArray);
        gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
        gl.bindVertexArray(null);
        this.tileTexture = createDataTexture(gl);
        this.pixelTexture = createDataTexture(gl);
    }
    /** Programs compile on first use: scenes without signs never pay for them. */
    findProgram(kind) {
        if (kind === "letterboard")
            return (this.letterboard ??= new SignProgram(this.gl, LETTERBOARD_FRAGMENT_SHADER));
        return (this.departure ??= new SignProgram(this.gl, DEPARTURE_FRAGMENT_SHADER));
    }
    /** Draws one sign pass over the current framebuffer; the caller's program must be bound again afterwards. */
    drawSignPass(pass, toLight) {
        const gl = this.gl, program = this.findProgram(pass.kind);
        gl.useProgram(program.program);
        gl.bindVertexArray(this.vertexArray);
        const u = (n) => program.findUniform(n);
        gl.uniform2f(u("uResolution"), gl.drawingBufferWidth, gl.drawingBufferHeight);
        gl.uniform2f(u("uToLight"), toLight.x, toLight.y);
        if (pass.kind === "letterboard")
            this.bindLetterboardUniforms(program, pass);
        else
            this.bindDepartureUniforms(program, pass);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.bindVertexArray(null);
        gl.activeTexture(gl.TEXTURE0);
    }
    bindLetterboardUniforms(program, pass) {
        const gl = this.gl, u = (n) => program.findUniform(n), d = pass.dpr, g = pass.geometry;
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, pass.texture);
        gl.uniform1i(u("uSdf"), 0);
        gl.uniform2f(u("uSdfOrigin"), pass.placement.originX, pass.placement.originY);
        gl.uniform2f(u("uSdfSize"), pass.placement.spanX, pass.placement.spanY);
        const tiles = packLetterboardTiles(g, d);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.tileTexture);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, tiles.width, tiles.height, 0, gl.RGBA, gl.FLOAT, tiles.data);
        gl.uniform1i(u("uTiles"), 1);
        gl.uniform4f(u("uFace"), g.face.x0 * d, g.face.y0 * d, g.face.x1 * d, g.face.y1 * d);
        gl.uniform1f(u("uFrame"), g.frame * d);
        gl.uniform1f(u("uPitch"), g.pitch * d);
        gl.uniform1f(u("uRail0"), g.rail0 * d);
        gl.uniform1i(u("uRowCount"), g.rows.length);
        gl.uniform3fv(u("uLetterAlbedo"), pass.colour.albedo);
        gl.uniform3fv(u("uLetterWall"), pass.colour.wall);
        gl.uniform3fv(u("uLetterGlow"), pass.colour.glow);
        gl.uniform1i(u("uNight"), pass.lit ? 1 : 0);
        gl.uniform1f(u("uShadowReach"), g.shadowReach * d);
    }
    bindDepartureUniforms(program, pass) {
        const gl = this.gl, u = (n) => program.findUniform(n), d = pass.dpr, g = pass.geometry;
        const pixels = pass.pixels.width * pass.pixels.height > 0 ? pass.pixels : { width: 1, height: 1, data: new Uint8Array(1) };
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.pixelTexture);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, pixels.width, pixels.height, 0, gl.RED, gl.UNSIGNED_BYTE, pixels.data);
        gl.uniform1i(u("uPixels"), 1);
        gl.uniform4f(u("uBoard"), g.slab.x0 * d, g.slab.y0 * d, g.slab.x1 * d, g.slab.y1 * d);
        gl.uniform4f(u("uTable"), g.table.x0 * d, g.table.y0 * d, g.table.x1 * d, g.table.y1 * d);
        gl.uniform2f(u("uOrigin"), g.originX * d, g.originY * d);
        gl.uniform1f(u("uPitch"), g.pitch * d);
        gl.uniform1i(u("uColumns"), g.columns);
        gl.uniform1i(u("uRows"), g.rows);
        gl.uniform3fv(u("uHue"), pass.hue);
        gl.uniform1f(u("uShadowReach"), g.shadowReach * d);
    }
}
