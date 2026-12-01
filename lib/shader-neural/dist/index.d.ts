import { type Layer, type Shape, type TensorBatch } from './graph.js';
import { type Adam, type Loss } from './reference.js';
import { type RayPassOptions, type UniformKind } from './webgl.js';
import { type TensorInput } from './gpu-tensor.js';
export { addFrom, bilinearAttention, concatFrom, dense, dropout, flatten, fourierFeatures, from, layerNorm, rayBins, relu, selfAttention, sigmoid, softmax, transformer, } from './graph.js';
export type { Layer, Shape, TensorBatch } from './graph.js';
export type { DrawUniforms, GpuTensor, GpuTensorView, TensorInput, RayPassOptions, UniformKind } from './webgl.js';
export { uploadTensor } from './gpu-tensor.js';
export declare const mse: () => Loss;
export declare const rgbaLoss: () => Loss;
export declare function adam({ learningRate, beta1, beta2, epsilon }?: {
    learningRate?: number | undefined;
    beta1?: number | undefined;
    beta2?: number | undefined;
    epsilon?: number | undefined;
}): Adam;
export type WeightSnapshot = {
    parameters: {
        name: string;
        shape: Shape;
        data: Float32Array;
    }[];
};
export type TrainingBatch = {
    inputs: TensorBatch;
    targets: TensorBatch;
};
export type TrainingMetrics = {
    loss: number;
    step: number;
};
type TrainerOptions = {
    loss: Loss;
    optimizer: Adam;
};
type ModelOptions = {
    gl: WebGL2RenderingContext;
    seed?: number;
};
type LayerOptions = {
    id?: string;
    save?: {
        scores?: string;
    };
};
export declare function glNeural({ inputShape }: {
    inputShape: Shape;
}): {
    addLayer(layer: Layer, options?: LayerOptions): /*elided*/ any;
    save(name: string): /*elided*/ any;
    compileCpu({ loss, optimizer, seed, dropoutSeed }: TrainerOptions & {
        seed?: number;
        dropoutSeed?: number;
    }): {
        predict(input: TensorBatch): TensorBatch;
        step({ inputs, targets }: TrainingBatch, { learningRate, dropoutRate }?: {
            learningRate?: number;
            dropoutRate?: number;
        }): TrainingMetrics;
        inspect(input: TensorBatch, { taps }?: {
            taps?: string[];
        }): {
            [k: string]: {
                shape: number[];
                data: Float32Array<ArrayBuffer>;
            };
        };
        snapshot: () => WeightSnapshot;
    };
    compileGpu({ gl, seed, loss, optimizer, batchCapacity }: ModelOptions & TrainerOptions & {
        batchCapacity: number;
    }): {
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
        apply(input: TensorInput): import("./gpu-tensor.js").GpuTensor;
        measure(input: TensorInput, targets: TensorInput): import("./gpu-tensor.js").GpuTensor;
        predict(input: TensorBatch): TensorBatch;
        evaluator(prefix: string): {
            source: string;
            weightsUniform: string;
        };
        evaluatorWeights(): WebGLTexture;
        compileRayPass<const U extends Record<string, UniformKind>>({ inputGLSL, uniforms, volumeSampler, evaluator }: RayPassOptions<U> & {
            volumeSampler?: string;
            evaluator?: {
                source: string;
                weightsUniform: string;
            };
        }): {
            draw(values: import("./webgl.js").DrawUniforms<U>, options?: {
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
        }): (initialSide: number) => import("./gpu-training.js").Volume;
    };
    compile({ gl, seed }: ModelOptions): {
        weightCount: number;
        apply(input: TensorInput): import("./gpu-tensor.js").GpuTensor;
        compileRayPass<const U extends Record<string, UniformKind>>(options: RayPassOptions<U>): {
            draw(values: import("./webgl.js").DrawUniforms<U>): void;
            dispose: () => void;
        };
        createTrainer: ({ loss, optimizer }: TrainerOptions) => {
            step({ inputs, targets }: TrainingBatch): Promise<TrainingMetrics>;
            setLearningRate(learningRate: number): void;
            dispose: () => void;
        };
        inspect(input: TensorBatch, { taps }?: {
            taps?: string[];
        }): {
            [k: string]: {
                shape: number[];
                data: Float32Array<ArrayBuffer>;
            };
        };
        snapshot(): WeightSnapshot;
        loadWeights(snapshot: WeightSnapshot): void;
        dispose(): void;
    };
};
