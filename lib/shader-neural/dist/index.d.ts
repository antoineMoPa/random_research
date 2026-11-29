import { type Layer, type Shape, type TensorBatch } from './graph.js';
import { type Adam, type Loss } from './reference.js';
import { type RayPassOptions, type UniformKind } from './webgl.js';
export { addFrom, concatFrom, dense, dropout, flatten, layerNorm, rayBins, relu, selfAttention, sigmoid, transformer, } from './graph.js';
export type { Layer, Shape, TensorBatch } from './graph.js';
export type { DrawUniforms, GpuTensor, RayPassOptions, UniformKind } from './webgl.js';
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
    compile({ gl, seed }: ModelOptions): {
        apply(input: TensorBatch): import("./webgl.js").GpuTensor;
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
