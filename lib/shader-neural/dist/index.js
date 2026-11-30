import { buildGraph, initialWeights, shapeEquals } from './graph.js';
import { createGpuTraining } from './gpu-training.js';
import { batchSize, createReference } from './reference.js';
import { createWebGL } from './webgl.js';
export { addFrom, bilinearAttention, concatFrom, dense, dropout, flatten, fourierFeatures, from, layerNorm, rayBins, relu, selfAttention, sigmoid, softmax, transformer, } from './graph.js';
export { uploadTensor } from './gpu-tensor.js';
export const mse = () => 'mse';
export const rgbaLoss = () => 'rgba';
function checkLearningRate(value) {
    if (!Number.isFinite(value) || value <= 0)
        throw new Error('Learning rate must be a positive finite number');
}
export function adam({ learningRate = 0.002, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8 } = {}) {
    checkLearningRate(learningRate);
    if (!Number.isFinite(epsilon) || epsilon <= 0 ||
        ![beta1, beta2].every(value => Number.isFinite(value) && value >= 0 && value < 1)) {
        throw new Error('Invalid Adam options');
    }
    return { learningRate, beta1, beta2, epsilon };
}
function snapshotWeights(graph, parameters) {
    return { parameters: graph.parameters.map(({ name, shape, offset, size }) => ({
            name, shape: [...shape], data: parameters.slice(offset, offset + size),
        })) };
}
function inspectTensors(graph, reference, input, taps) {
    const count = batchSize(graph, input, 0);
    const width = graph.nodes[0].size;
    const requested = taps.map(name => {
        if (!Object.hasOwn(graph.taps, name))
            throw new Error('Unknown saved tensor ' + name);
        const index = graph.taps[name];
        const { shape, size } = graph.nodes[index];
        return { name, index, size, shape: [count, ...shape], data: new Float32Array(count * size) };
    });
    for (let row = 0; row < count; row++) {
        reference.forward(input.data.subarray(row * width, (row + 1) * width));
        for (const { index, size, data } of requested)
            data.set(reference.values[index], row * size);
    }
    return Object.fromEntries(requested.map(({ name, shape, data }) => [name, { shape, data }]));
}
function trainerSettings({ loss, optimizer }) {
    if (loss !== 'mse' && loss !== 'rgba')
        throw new Error('Unsupported training loss');
    return adam(optimizer);
}
export function glNeural({ inputShape }) {
    const entries = [];
    const shape = [...inputShape];
    const builder = {
        addLayer(layer, options = {}) {
            entries.push({ layer, options });
            return builder;
        },
        save(name) {
            entries.push({ save: name });
            return builder;
        },
        // For callers that already own a CPU worker and its batch scheduling.
        compileCpu({ loss, optimizer, seed = 42, dropoutSeed = seed }) {
            const graph = buildGraph(shape, entries);
            const parameters = initialWeights(graph, seed);
            const settings = trainerSettings({ loss, optimizer });
            const model = createReference(graph, parameters, dropoutSeed);
            return {
                predict(input) {
                    const count = batchSize(graph, input, 0);
                    const width = graph.nodes[0].size;
                    const output = graph.nodes[graph.output];
                    const data = new Float32Array(count * output.size);
                    for (let row = 0; row < count; row++) {
                        data.set(model.forward(input.data.subarray(row * width, (row + 1) * width)), row * output.size);
                    }
                    return { data, shape: [count, ...output.shape] };
                },
                step({ inputs, targets }, { learningRate = settings.learningRate, dropoutRate } = {}) {
                    checkLearningRate(learningRate);
                    if (dropoutRate !== undefined && (!Number.isFinite(dropoutRate) || dropoutRate < 0 || dropoutRate >= 1)) {
                        throw new Error('Dropout rate must be in [0, 1)');
                    }
                    return model.step(inputs, targets, loss, { ...settings, learningRate }, dropoutRate);
                },
                inspect(input, { taps = Object.keys(graph.taps) } = {}) {
                    return inspectTensors(graph, model, input, taps);
                },
                snapshot: () => snapshotWeights(graph, parameters),
            };
        },
        compileGpu({ gl, seed = 42, loss, optimizer, batchCapacity }) {
            return createGpuTraining(buildGraph(shape, entries), gl, seed, batchCapacity, loss, trainerSettings({ loss, optimizer }));
        },
        compile({ gl, seed = 42 }) {
            const graph = buildGraph(shape, entries);
            const gpu = createWebGL(graph, gl);
            const parameters = initialWeights(graph, seed);
            let releaseTrainer;
            let disposed = false;
            let inspection;
            function ensureAlive() {
                if (disposed)
                    throw new Error('The model has been disposed');
            }
            function createTrainer({ loss, optimizer }) {
                ensureAlive();
                if (releaseTrainer)
                    throw new Error('Dispose the current trainer before creating another one');
                const settings = trainerSettings({ loss, optimizer });
                const worker = new Worker(new URL('./trainer-worker.js?v=3', import.meta.url), { type: 'module' });
                let pending;
                let failure;
                function dispose(reason = new Error('The trainer has been disposed')) {
                    if (failure)
                        return;
                    failure = reason;
                    worker.terminate();
                    releaseTrainer = undefined;
                    pending?.reject(reason);
                    pending = undefined;
                }
                releaseTrainer = () => dispose();
                worker.onerror = event => dispose(new Error(event.message || 'Training worker failed'));
                worker.onmessageerror = () => dispose(new Error('Could not read the training worker response'));
                worker.onmessage = ({ data }) => {
                    if (data.type === 'error' && data.fatal) {
                        dispose(new Error(data.message));
                        return;
                    }
                    const operation = pending;
                    pending = undefined;
                    if (!operation)
                        return;
                    if (data.type === 'error') {
                        operation.reject(new Error(data.message));
                        return;
                    }
                    parameters.set(data.weights);
                    gpu.invalidate();
                    operation.resolve({ loss: data.loss, step: data.step });
                };
                try {
                    const init = { type: 'init', graph, weights: parameters.slice(), seed, loss, optimizer: settings };
                    worker.postMessage(init, [init.weights.buffer]);
                }
                catch (error) {
                    dispose();
                    throw error;
                }
                return {
                    async step({ inputs, targets }) {
                        if (failure)
                            throw failure;
                        if (pending)
                            throw new Error('Await the current training batch before starting another');
                        const count = batchSize(graph, inputs, 0);
                        if (batchSize(graph, targets, graph.output) !== count)
                            throw new Error('Input and target batch lengths must match');
                        return new Promise((resolve, reject) => {
                            pending = { resolve, reject };
                            try {
                                const request = { type: 'step', inputs, targets, learningRate: settings.learningRate };
                                worker.postMessage(request);
                            }
                            catch (error) {
                                pending = undefined;
                                reject(error);
                            }
                        });
                    },
                    setLearningRate(learningRate) {
                        if (failure)
                            throw failure;
                        checkLearningRate(learningRate);
                        settings.learningRate = learningRate;
                    },
                    dispose: () => dispose(),
                };
            }
            return {
                weightCount: graph.weightCount,
                apply(input) {
                    ensureAlive();
                    return gpu.apply(input, parameters);
                },
                compileRayPass(options) {
                    ensureAlive();
                    return gpu.compileRayPass(options, () => parameters);
                },
                createTrainer,
                inspect(input, { taps = Object.keys(graph.taps) } = {}) {
                    ensureAlive();
                    const reference = inspection ??= createReference(graph, parameters, seed);
                    return inspectTensors(graph, reference, input, taps);
                },
                snapshot() {
                    ensureAlive();
                    return snapshotWeights(graph, parameters);
                },
                loadWeights(snapshot) {
                    ensureAlive();
                    if (releaseTrainer)
                        throw new Error('Dispose the trainer before replacing model weights');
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
                    for (const { name, offset } of graph.parameters)
                        parameters.set(byName.get(name).data, offset);
                    gpu.invalidate();
                },
                dispose() {
                    if (disposed)
                        return;
                    releaseTrainer?.();
                    disposed = true;
                    inspection = undefined;
                    gpu.dispose();
                },
            };
        },
    };
    return builder;
}
