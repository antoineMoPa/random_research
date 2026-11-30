import { type Graph } from './graph.js';
import { type TensorInput, type GpuTensor } from './gpu-tensor.js';
export type { GpuTensor, GpuTensorView, TensorInput } from './gpu-tensor.js';
export declare function evaluationSource(graph: Graph, stride: number, packed?: boolean): string;
export type UniformKind = 'float' | 'int' | 'vec2' | 'vec3' | 'vec4';
type Uniforms = Record<string, UniformKind>;
type UniformValue<T> = T extends 'vec2' ? readonly [number, number] : T extends 'vec3' ? readonly [number, number, number] : T extends 'vec4' ? readonly [number, number, number, number] : number;
export type DrawUniforms<T extends Uniforms> = {
    [K in keyof T]: UniformValue<T[K]>;
};
export type RayPassOptions<T extends Uniforms> = {
    inputGLSL: string;
    uniforms: T;
};
export declare function createWebGL(graph: Graph, gl: WebGL2RenderingContext): {
    apply: (input: TensorInput, weights: Float32Array) => GpuTensor;
    compileRayPass: <T extends Uniforms>({ uniforms, inputGLSL }: RayPassOptions<T>, weights: () => Float32Array) => {
        draw(values: DrawUniforms<T>): void;
        dispose: () => void;
    };
    invalidate(): void;
    dispose(): void;
};
