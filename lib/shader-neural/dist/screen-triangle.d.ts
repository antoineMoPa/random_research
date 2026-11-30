export declare const fullscreenVertex = "#version 300 es\nlayout(location = 0) in vec2 position;\nvoid main() { gl_Position = vec4(position, 0.0, 1.0); }";
export declare function createFullscreenTriangle(gl: WebGL2RenderingContext): {
    vao: WebGLVertexArrayObject;
    dispose(): void;
};
