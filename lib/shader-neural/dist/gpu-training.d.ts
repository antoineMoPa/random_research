import type { WeightSnapshot } from './index.js';
import { type Graph, type TensorBatch } from './graph.js';
import { type Adam, type Loss } from './reference.js';
import { type TensorInput, type GpuTensor } from './gpu-tensor.js';
import { type DrawUniforms, type RayPassOptions, type UniformKind } from './webgl.js';
export type Volume = {
    texture: WebGLTexture;
    weights: WebGLTexture;
    readonly side: number;
    refresh(side?: number): void;
    drawSlice(slice: number): void;
    dispose(): void;
};
type Evaluator = {
    source: string;
    weightsUniform: string;
};
export declare function createGpuTraining(graph: Graph, gl: WebGL2RenderingContext, seed: number, capacity: number, loss: Loss, optimizer: Adam): {
    weightCount: number;
    readonly stepCount: number;
    reset: () => void;
    dispose: () => void;
    setLearningRate(rate: number): void;
    step(inputs: TensorInput, targets: TensorInput, overrides?: {
        dropoutRate?: number;
        measureLoss?: boolean;
    }): number;
    readLoss(): number | undefined;
    drainLosses(): number[];
    fence(): () => boolean;
    /** Replace weights atomically and start a fresh Adam optimization run. */
    loadWeights(snapshot: WeightSnapshot): void;
    snapshot(): {
        parameters: {
            name: string;
            shape: number[];
            data: Float32Array<ArrayBuffer>;
        }[];
    };
    inspect(input: TensorBatch, { taps }?: {
        taps?: string[];
    }): {
        [k: string]: {
            shape: number[];
            data: Float32Array<ArrayBuffer>;
        };
    };
    /** Owned packed output texture. No readback; valid until disposed or model disposal. */
    apply(input: TensorInput): GpuTensor;
    /** Per-channel mean absolute errors reduced on GPU. Only result.read() downloads them. */
    measure(input: TensorInput, targets: TensorInput): GpuTensor;
    predict(input: TensorBatch): TensorBatch;
    evaluator(prefix: string): Evaluator;
    /** Model-owned texture for the current evaluator weights. Reused on subsequent calls. */
    evaluatorWeights(): WebGLTexture;
    compileRayPass<const U extends Record<string, UniformKind>>({ inputGLSL, uniforms, volumeSampler, evaluator }: RayPassOptions<U> & {
        volumeSampler?: string;
        evaluator?: Evaluator;
    }): {
        draw(values: DrawUniforms<U>, options?: {
            viewport?: readonly [number, number, number, number];
            volume?: WebGLTexture;
            blend?: boolean;
            evaluatorWeights?: WebGLTexture;
            scissor?: readonly [number, number, number, number];
            target?: {
                framebuffer: WebGLFramebuffer;
                width: number;
                height: number;
            };
        }): void;
    };
    compileVolumeSampler(outputGLSL: string, { format }?: {
        format?: "rgba8" | "rgba16f" | "r16f";
    }): (initialSide: number) => Volume;
};
export {};
