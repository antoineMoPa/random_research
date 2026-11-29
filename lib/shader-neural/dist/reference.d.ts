import { type Graph, type TensorBatch } from './graph.js';
export type Loss = 'mse' | 'rgba';
export type Adam = {
    learningRate: number;
    beta1: number;
    beta2: number;
    epsilon: number;
};
export declare function batchSize(graph: Graph, batch: TensorBatch, node: number): number;
export declare function createReference(graph: Graph, parameters: Float32Array, seed: number): {
    forward: (input: Float32Array, training?: boolean) => Float32Array<ArrayBuffer>;
    step: (inputs: TensorBatch, targets: TensorBatch, loss: Loss, optimizer: Adam) => {
        loss: number;
        step: number;
    };
    values: Float32Array<ArrayBuffer>[];
};
