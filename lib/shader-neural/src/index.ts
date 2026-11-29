import { buildGraph, initialWeights, shapeEquals, type Entry, type Layer, type Shape, type TensorBatch } from './graph.js';
import { batchSize, createReference, type Adam, type Loss } from './reference.js';
import { createWebGL, type RayPassOptions, type UniformKind } from './webgl.js';
import { type Request, type Response } from './trainer-worker.js';

export {
  addFrom, concatFrom, dense, dropout, flatten, layerNorm, rayBins, relu,
  selfAttention, sigmoid, transformer,
} from './graph.js';
export type { Layer, Shape, TensorBatch } from './graph.js';
export type { DrawUniforms, GpuTensor, RayPassOptions, UniformKind } from './webgl.js';

export const mse = (): Loss => 'mse';
export const rgbaLoss = (): Loss => 'rgba';

function checkLearningRate(value: number) {
  if (!Number.isFinite(value) || value <= 0) throw new Error('Learning rate must be a positive finite number');
}

export function adam({ learningRate = 0.002, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8 } = {}): Adam {
  checkLearningRate(learningRate);
  if (!Number.isFinite(epsilon) || epsilon <= 0 ||
      ![beta1, beta2].every(value => Number.isFinite(value) && value >= 0 && value < 1)) {
    throw new Error('Invalid Adam options');
  }
  return { learningRate, beta1, beta2, epsilon };
}

export type WeightSnapshot = { parameters: { name: string; shape: Shape; data: Float32Array }[] };
export type TrainingBatch = { inputs: TensorBatch; targets: TensorBatch };
export type TrainingMetrics = { loss: number; step: number };
type TrainerOptions = { loss: Loss; optimizer: Adam };
type ModelOptions = { gl: WebGL2RenderingContext; seed?: number };
type LayerOptions = { id?: string; save?: { scores?: string } };

export function glNeural({ inputShape }: { inputShape: Shape }) {
  const entries: Entry[] = [];
  const shape = [...inputShape];

  const builder = {
    addLayer(layer: Layer, options: LayerOptions = {}) {
      entries.push({ layer, options });
      return builder;
    },
    save(name: string) {
      entries.push({ save: name });
      return builder;
    },
    compile({ gl, seed = 42 }: ModelOptions) {
      const graph = buildGraph(shape, entries);
      const gpu = createWebGL(graph, gl);
      const parameters = initialWeights(graph, seed);
      let releaseTrainer: (() => void) | undefined;
      let disposed = false;

      function ensureAlive() {
        if (disposed) throw new Error('The model has been disposed');
      }

      function createTrainer({ loss, optimizer }: TrainerOptions) {
        ensureAlive();
        if (releaseTrainer) throw new Error('Dispose the current trainer before creating another one');
        if (loss !== 'mse' && loss !== 'rgba') throw new Error('Unsupported training loss');
        const settings = adam(optimizer);
        const worker = new Worker(new URL('./trainer-worker.js?v=2', import.meta.url), { type: 'module' });
        let pending: { resolve: (value: TrainingMetrics) => void; reject: (reason: Error) => void } | undefined;
        let failure: Error | undefined;

        function dispose(reason = new Error('The trainer has been disposed')) {
          if (failure) return;
          failure = reason;
          worker.terminate();
          releaseTrainer = undefined;
          pending?.reject(reason);
          pending = undefined;
        }
        releaseTrainer = () => dispose();
        worker.onerror = event => dispose(new Error(event.message || 'Training worker failed'));
        worker.onmessageerror = () => dispose(new Error('Could not read the training worker response'));
        worker.onmessage = ({ data }: MessageEvent<Response>) => {
          if (data.type === 'error' && data.fatal) {
            dispose(new Error(data.message));
            return;
          }
          const operation = pending;
          pending = undefined;
          if (!operation) return;
          if (data.type === 'error') {
            operation.reject(new Error(data.message));
            return;
          }
          parameters.set(data.weights);
          gpu.invalidate();
          operation.resolve({ loss: data.loss, step: data.step });
        };
        try {
          const init: Request = { type: 'init', graph, weights: parameters.slice(), seed, loss, optimizer: settings };
          worker.postMessage(init, [init.weights.buffer]);
        } catch (error) {
          dispose();
          throw error;
        }
        return {
          async step({ inputs, targets }: TrainingBatch): Promise<TrainingMetrics> {
            if (failure) throw failure;
            if (pending) throw new Error('Await the current training batch before starting another');
            const count = batchSize(graph, inputs, 0);
            if (batchSize(graph, targets, graph.output) !== count) throw new Error('Input and target batch lengths must match');
            return new Promise((resolve, reject) => {
              pending = { resolve, reject };
              try {
                const request: Request = { type: 'step', inputs, targets, learningRate: settings.learningRate };
                worker.postMessage(request);
              } catch (error) {
                pending = undefined;
                reject(error);
              }
            });
          },
          setLearningRate(learningRate: number) {
            if (failure) throw failure;
            checkLearningRate(learningRate);
            settings.learningRate = learningRate;
          },
          dispose: () => dispose(),
        };
      }

      return {
        apply(input: TensorBatch) {
          ensureAlive();
          return gpu.apply(input, parameters);
        },
        compileRayPass<const U extends Record<string, UniformKind>>(options: RayPassOptions<U>) {
          ensureAlive();
          return gpu.compileRayPass(options, () => parameters);
        },
        createTrainer,
        inspect(input: TensorBatch, { taps = Object.keys(graph.taps) }: { taps?: string[] } = {}) {
          ensureAlive();
          const count = batchSize(graph, input, 0);
          const width = graph.nodes[0].size;
          const requested = taps.map(name => {
            if (!Object.hasOwn(graph.taps, name)) throw new Error('Unknown saved tensor ' + name);
            const index = graph.taps[name];
            const { shape, size } = graph.nodes[index];
            return { name, index, size, shape: [count, ...shape], data: new Float32Array(count * size) };
          });
          const reference = createReference(graph, parameters, seed);
          for (let row = 0; row < count; row++) {
            reference.forward(input.data.subarray(row * width, (row + 1) * width));
            for (const { index, size, data } of requested) data.set(reference.values[index], row * size);
          }
          return Object.fromEntries(requested.map(({ name, shape, data }) => [name, { shape, data }]));
        },
        snapshot(): WeightSnapshot {
          ensureAlive();
          return { parameters: graph.parameters.map(({ name, shape, offset, size }) => ({
            name, shape: [...shape], data: parameters.slice(offset, offset + size),
          })) };
        },
        loadWeights(snapshot: WeightSnapshot) {
          ensureAlive();
          if (releaseTrainer) throw new Error('Dispose the trainer before replacing model weights');
          const byName = new Map(snapshot.parameters.map(parameter => [parameter.name, parameter]));
          if (byName.size !== graph.parameters.length || byName.size !== snapshot.parameters.length) {
            throw new Error('Checkpoint parameter names do not match the model');
          }
          for (const { name, shape, size } of graph.parameters) {
            const entry = byName.get(name);
            if (!entry || !shapeEquals(shape, entry.shape) || entry.data.length !== size || !entry.data.every(Number.isFinite)) {
              throw new Error('Checkpoint parameter does not match ' + name);
            }
          }
          for (const { name, offset } of graph.parameters) parameters.set(byName.get(name)!.data, offset);
          gpu.invalidate();
        },
        dispose() {
          if (disposed) return;
          releaseTrainer?.();
          disposed = true;
          gpu.dispose();
        },
      };
    },
  };
  return builder;
}
