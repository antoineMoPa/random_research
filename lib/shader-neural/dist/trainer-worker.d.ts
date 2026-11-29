import { type Graph, type TensorBatch } from './graph.js';
import { type Adam, type Loss } from './reference.js';
export type Request = {
    type: 'init';
    graph: Graph;
    weights: Float32Array;
    seed: number;
    loss: Loss;
    optimizer: Adam;
} | {
    type: 'step';
    inputs: TensorBatch;
    targets: TensorBatch;
    learningRate: number;
};
export type Response = {
    type: 'step';
    loss: number;
    step: number;
    weights: Float32Array;
} | {
    type: 'error';
    message: string;
    fatal: boolean;
};
