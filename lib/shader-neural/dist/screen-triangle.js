export const fullscreenVertex = `#version 300 es
layout(location = 0) in vec2 position;
void main() { gl_Position = vec4(position, 0.0, 1.0); }`;
export function createFullscreenTriangle(gl) {
    const vao = gl.createVertexArray();
    const vertices = gl.createBuffer();
    if (!vao || !vertices) {
        gl.deleteVertexArray(vao);
        gl.deleteBuffer(vertices);
        throw new Error('Could not allocate a WebGL fullscreen triangle');
    }
    const previousVao = gl.getParameter(gl.VERTEX_ARRAY_BINDING);
    const previousBuffer = gl.getParameter(gl.ARRAY_BUFFER_BINDING);
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vertices);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(previousVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, previousBuffer);
    return {
        vao,
        dispose() {
            gl.deleteVertexArray(vao);
            gl.deleteBuffer(vertices);
        },
    };
}
