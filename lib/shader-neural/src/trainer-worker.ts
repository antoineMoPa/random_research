import { type Graph, type TensorBatch } from './graph.js';
import { createReference, type Adam, type Loss } from './reference.js';

export type Request =
  | { type: 'init'; graph: Graph; weights: Float32Array; seed: number; loss: Loss; optimizer: Adam }
  | { type: 'step'; inputs: TensorBatch; targets: TensorBatch; learningRate: number };

export type Response =
  | { type: 'step'; loss: number; step: number; weights: Float32Array }
  | { type: 'error'; message: string; fatal: boolean };

let run: ((inputs: TensorBatch, targets: TensorBatch, learningRate: number) => void) | undefined;

function send(message: Response, transfer: Transferable[] = []) {
  self.postMessage(message, { transfer });
}

self.onmessage = ({ data }: MessageEvent<Request>) => {
  try {
    if (data.type === 'init') {
      const { graph, weights, seed, loss, optimizer } = data;
      const model = createReference(graph, weights, seed);
      run = (inputs, targets, learningRate) => {
        const update = model.step(inputs, targets, loss, { ...optimizer, learningRate });
        const latest = weights.slice();
        send({ type: 'step', weights: latest, ...update }, [latest.buffer]);
      };
    } else {
      if (!run) throw new Error('Trainer is not initialized');
      run(data.inputs, data.targets, data.learningRate);
    }
  } catch (error) {
    send({ type: 'error', message: error instanceof Error ? error.message : String(error), fatal: !run });
  }
};
