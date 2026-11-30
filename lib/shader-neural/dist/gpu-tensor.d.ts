import { type Graph, type Shape, type TensorBatch } from './graph.js';
/** RGBA32F rows: texel x stores features 4*x through 4*x+3. Same-context only. */
export type GpuTensorView = {
    readonly gl: WebGL2RenderingContext;
    readonly texture: WebGLTexture;
    readonly width: number;
    readonly height: number;
    readonly shape: Shape;
};
export type GpuTensor = GpuTensorView & {
    read(): Float32Array;
    dispose(): void;
};
export type TensorInput = TensorBatch | GpuTensorView;
export declare function tensorBatchSize(graph: Graph, input: TensorInput, node: number, gl: WebGL2RenderingContext): number;
/** Allocate an owned GPU result. Only read() transfers its contents to JavaScript. */
export declare function createGpuTensor(gl: WebGL2RenderingContext, shape: Shape, onDispose?: (dispose: () => void) => void): {
    gl: WebGL2RenderingContext;
    width: number;
    height: number;
    shape: number[];
    readonly texture: WebGLTexture;
    framebuffer: WebGLFramebuffer;
    read(): Float32Array<ArrayBuffer>;
    dispose: () => void;
};
/** Upload a CPU batch once for repeated GPU inference, training, or metrics. Caller owns the result. */
export declare function uploadTensor(gl: WebGL2RenderingContext, input: TensorBatch): GpuTensor;
