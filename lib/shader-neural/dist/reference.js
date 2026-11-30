import { seededRandom, shapeEquals } from './graph.js';
export function batchSize(graph, batch, node) {
    const [count, ...shape] = batch.shape;
    const expected = graph.nodes[node];
    if (!Number.isSafeInteger(count) || count < 1 || !shapeEquals(shape, expected.shape) ||
        !(batch.data instanceof Float32Array) || batch.data.length !== count * expected.size) {
        throw new Error('Expected a Float32Array with shape [batch, ' + expected.shape.join(', ') + ']');
    }
    return count;
}
export function createReference(graph, parameters, dropoutSeed) {
    const { nodes } = graph;
    const values = nodes.map(node => new Float32Array(node.size));
    const derivatives = nodes.map(node => new Float64Array(node.size));
    const gradient = new Float64Array(parameters.length);
    const moments = new Float64Array(parameters.length);
    const squares = new Float64Array(parameters.length);
    const random = seededRandom(dropoutSeed);
    // Dropout masks and LayerNorm intermediates belong to the current sample.
    const cache = nodes.map(node => new Float64Array(node.kind === 'layerNorm' ? node.size + node.size / node.width
        : node.kind === 'dropout' ? node.size : 0));
    let steps = 0;
    function forward(input, training = false, dropoutRate) {
        values[0].set(input);
        for (let index = 1; index < nodes.length; index++) {
            const node = nodes[index];
            const source = values[node.inputs[0]];
            const other = values[node.inputs[1]];
            const output = values[index];
            switch (node.kind) {
                case 'flatten':
                    output.set(source);
                    break;
                case 'add':
                    for (let i = 0; i < output.length; i++)
                        output[i] = source[i] + other[i];
                    break;
                case 'concat':
                    output.set(source);
                    output.set(other, source.length);
                    break;
                case 'relu':
                    for (let i = 0; i < output.length; i++)
                        output[i] = Math.max(0, source[i]);
                    break;
                case 'sigmoid':
                    for (let i = 0; i < output.length; i++)
                        output[i] = 1 / (1 + Math.exp(-source[i]));
                    break;
                case 'dropout': {
                    const mask = cache[index];
                    const keep = 1 - (dropoutRate ?? node.rate);
                    for (let i = 0; i < source.length; i++) {
                        mask[i] = training && keep < 1 ? (random() < keep ? 1 / keep : 0) : 1;
                        output[i] = mask[i] * source[i];
                    }
                    break;
                }
                case 'fourierFeatures':
                    for (let i = 0; i < source.length; i++) {
                        for (let band = 0; band < node.bands; band++) {
                            const phase = source[i] * node.frequencies[i][band];
                            const index = 2 * (i * node.bands + band);
                            output[index] = node.amplitude * Math.sin(phase);
                            output[index + 1] = node.amplitude * Math.cos(phase);
                        }
                    }
                    break;
                case 'rayBins': {
                    output.fill(0);
                    for (let i = 0; i < source.length; i++) {
                        const x = (Math.max(-1, Math.min(1, source[i])) + 1) * (node.bins - 1) / 2;
                        const bin = Math.min(node.bins - 2, Math.floor(x));
                        output[i * node.bins + bin] = 1 - (x - bin);
                        output[i * node.bins + bin + 1] = x - bin;
                    }
                    break;
                }
                case 'dense': {
                    const { inputWidth, units, weights, bias } = node;
                    for (let row = 0; row < source.length / inputWidth; row++) {
                        for (let unit = 0; unit < units; unit++) {
                            let sum = bias === null ? 0 : parameters[bias + unit];
                            for (let i = 0; i < inputWidth; i++)
                                sum += source[row * inputWidth + i] * parameters[weights + unit * inputWidth + i];
                            output[row * units + unit] = sum;
                        }
                    }
                    break;
                }
                case 'layerNorm': {
                    const { width, epsilon, scale, gain, bias } = node;
                    const state = cache[index];
                    for (let start = 0; start < source.length; start += width) {
                        let mean = 0;
                        for (let i = 0; i < width; i++)
                            mean += source[start + i] / width;
                        let variance = 0;
                        for (let i = 0; i < width; i++)
                            variance += (source[start + i] - mean) ** 2 / width;
                        const inverse = 1 / Math.sqrt(variance + epsilon);
                        state[source.length + start / width] = inverse;
                        for (let i = 0; i < width; i++) {
                            const centered = (source[start + i] - mean) * inverse;
                            state[start + i] = centered;
                            output[start + i] = gain === null || bias === null
                                ? centered * scale
                                : centered * scale * parameters[gain + i] + parameters[bias + i];
                        }
                    }
                    break;
                }
                case 'softmax': {
                    const { width } = node;
                    for (let start = 0; start < source.length; start += width) {
                        let peak = -Infinity, total = 0;
                        for (let i = 0; i < width; i++)
                            peak = Math.max(peak, source[start + i]);
                        for (let i = 0; i < width; i++) {
                            output[start + i] = Math.exp(source[start + i] - peak);
                            total += output[start + i];
                        }
                        for (let i = 0; i < width; i++)
                            output[start + i] /= total;
                    }
                    break;
                }
                case 'scores':
                case 'mix': {
                    const { tokens, heads, headWidth, scale } = node;
                    const width = heads * headWidth;
                    output.fill(0);
                    for (let h = 0; h < heads; h++) {
                        for (let q = 0; q < tokens; q++) {
                            for (let k = 0; k < tokens; k++) {
                                const score = (h * tokens + q) * tokens + k;
                                const start = q * width + h * headWidth;
                                const key = k * width + h * headWidth;
                                if (node.kind === 'scores') {
                                    let dot = 0;
                                    for (let j = 0; j < headWidth; j++)
                                        dot += source[start + j] * other[key + j];
                                    output[score] = dot * scale;
                                }
                                else {
                                    for (let j = 0; j < headWidth; j++)
                                        output[start + j] += scale * source[score] * other[key + j];
                                }
                            }
                        }
                    }
                    break;
                }
            }
        }
        return values[graph.output];
    }
    function backward() {
        for (let index = nodes.length - 1; index > 0; index--) {
            const node = nodes[index];
            const source = values[node.inputs[0]];
            const other = values[node.inputs[1]];
            const inputGradient = derivatives[node.inputs[0]];
            const otherGradient = derivatives[node.inputs[1]];
            const outputGradient = derivatives[index];
            const output = values[index];
            switch (node.kind) {
                case 'flatten':
                    for (let i = 0; i < output.length; i++)
                        inputGradient[i] += outputGradient[i];
                    break;
                case 'add':
                    for (let i = 0; i < output.length; i++) {
                        inputGradient[i] += outputGradient[i];
                        otherGradient[i] += outputGradient[i];
                    }
                    break;
                case 'concat':
                    for (let i = 0; i < source.length; i++)
                        inputGradient[i] += outputGradient[i];
                    for (let i = 0; i < other.length; i++)
                        otherGradient[i] += outputGradient[source.length + i];
                    break;
                case 'relu':
                    for (let i = 0; i < output.length; i++)
                        if (source[i] > 0)
                            inputGradient[i] += outputGradient[i];
                    break;
                case 'sigmoid':
                    for (let i = 0; i < output.length; i++)
                        inputGradient[i] += outputGradient[i] * output[i] * (1 - output[i]);
                    break;
                case 'dropout':
                    for (let i = 0; i < output.length; i++)
                        inputGradient[i] += outputGradient[i] * cache[index][i];
                    break;
                case 'fourierFeatures':
                    for (let i = 0; i < source.length; i++) {
                        for (let band = 0; band < node.bands; band++) {
                            const radians = node.frequencies[i][band];
                            const phase = source[i] * radians;
                            const index = 2 * (i * node.bands + band);
                            inputGradient[i] += node.amplitude * radians * (Math.cos(phase) * outputGradient[index] - Math.sin(phase) * outputGradient[index + 1]);
                        }
                    }
                    break;
                case 'rayBins':
                    for (let i = 0; i < source.length; i++) {
                        if (source[i] < -1 || source[i] > 1)
                            continue;
                        const x = (source[i] + 1) * (node.bins - 1) / 2;
                        const bin = i * node.bins + Math.min(node.bins - 2, Math.floor(x));
                        inputGradient[i] += (outputGradient[bin + 1] - outputGradient[bin]) * (node.bins - 1) / 2;
                    }
                    break;
                case 'dense': {
                    const { inputWidth, units, weights, bias } = node;
                    for (let row = 0; row < source.length / inputWidth; row++) {
                        for (let unit = 0; unit < units; unit++) {
                            const delta = outputGradient[row * units + unit];
                            if (bias !== null)
                                gradient[bias + unit] += delta;
                            for (let i = 0; i < inputWidth; i++) {
                                const weight = weights + unit * inputWidth + i;
                                const input = row * inputWidth + i;
                                gradient[weight] += delta * source[input];
                                inputGradient[input] += delta * parameters[weight];
                            }
                        }
                    }
                    break;
                }
                case 'layerNorm': {
                    const { width, scale, gain, bias } = node;
                    const state = cache[index];
                    for (let start = 0; start < source.length; start += width) {
                        let mean = 0, correlation = 0;
                        for (let i = 0; i < width; i++) {
                            const delta = outputGradient[start + i];
                            const centered = state[start + i];
                            if (gain !== null)
                                gradient[gain + i] += delta * centered * scale;
                            if (bias !== null)
                                gradient[bias + i] += delta;
                            const scaled = delta * scale * (gain === null ? 1 : parameters[gain + i]);
                            mean += scaled / width;
                            correlation += scaled * centered / width;
                        }
                        for (let i = 0; i < width; i++) {
                            const delta = outputGradient[start + i] * scale * (gain === null ? 1 : parameters[gain + i]);
                            inputGradient[start + i] += state[source.length + start / width] * (delta - mean - state[start + i] * correlation);
                        }
                    }
                    break;
                }
                case 'softmax':
                    for (let start = 0; start < source.length; start += node.width) {
                        let weighted = 0;
                        for (let i = start; i < start + node.width; i++)
                            weighted += output[i] * outputGradient[i];
                        for (let i = start; i < start + node.width; i++)
                            inputGradient[i] += output[i] * (outputGradient[i] - weighted);
                    }
                    break;
                case 'scores':
                case 'mix': {
                    const { tokens, heads, headWidth, scale } = node;
                    const width = heads * headWidth;
                    for (let h = 0; h < heads; h++) {
                        for (let q = 0; q < tokens; q++) {
                            for (let k = 0; k < tokens; k++) {
                                const score = (h * tokens + q) * tokens + k;
                                const query = q * width + h * headWidth;
                                const key = k * width + h * headWidth;
                                for (let j = 0; j < headWidth; j++) {
                                    if (node.kind === 'scores') {
                                        const delta = outputGradient[score] * scale;
                                        inputGradient[query + j] += delta * other[key + j];
                                        otherGradient[key + j] += delta * source[query + j];
                                    }
                                    else {
                                        const delta = outputGradient[query + j] * scale;
                                        inputGradient[score] += delta * other[key + j];
                                        otherGradient[key + j] += delta * source[score];
                                    }
                                }
                            }
                        }
                    }
                    break;
                }
            }
        }
    }
    function step(inputs, targets, loss, optimizer, dropoutRate) {
        const count = batchSize(graph, inputs, 0);
        if (batchSize(graph, targets, graph.output) !== count)
            throw new Error('Input and target batch lengths must match');
        if (!inputs.data.every(Number.isFinite) || !targets.data.every(Number.isFinite))
            throw new Error('Training tensors must be finite');
        const inputWidth = nodes[0].size;
        const width = nodes[graph.output].size;
        if (loss === 'rgba') {
            if (!shapeEquals(nodes[graph.output].shape, [4]) || nodes[graph.output].kind !== 'sigmoid') {
                throw new Error('RGBA loss expects four sigmoid outputs');
            }
            if (!targets.data.every(value => value >= 0 && value <= 1))
                throw new Error('RGBA targets must be in [0, 1]');
        }
        gradient.fill(0);
        let total = 0;
        for (let sample = 0; sample < count; sample++) {
            const output = forward(inputs.data.subarray(sample * inputWidth, (sample + 1) * inputWidth), true, dropoutRate);
            const start = sample * width;
            const alpha = targets.data[start + 3];
            for (const derivative of derivatives)
                derivative.fill(0);
            for (let i = 0; i < width; i++) {
                const target = targets.data[start + i];
                const difference = output[i] - target;
                if (loss === 'rgba' && i === 3) {
                    const logits = values[nodes[graph.output].inputs[0]];
                    const logit = logits[i];
                    total += Math.max(logit, 0) - target * logit + Math.log1p(Math.exp(-Math.abs(logit)));
                    derivatives[nodes[graph.output].inputs[0]][i] += difference;
                }
                else {
                    const weight = loss === 'rgba' ? alpha : 2 / width;
                    total += 0.5 * weight * difference ** 2;
                    derivatives[graph.output][i] = weight * difference;
                }
            }
            backward();
        }
        if (!Number.isFinite(total) || !gradient.every(Number.isFinite))
            throw new Error('Training produced a non-finite loss or gradient');
        steps++;
        const { learningRate, beta1, beta2, epsilon } = optimizer;
        const first = 1 - beta1 ** steps;
        const second = 1 - beta2 ** steps;
        for (let i = 0; i < parameters.length; i++) {
            const sample = gradient[i] / count;
            moments[i] = beta1 * moments[i] + (1 - beta1) * sample;
            squares[i] = beta2 * squares[i] + (1 - beta2) * sample ** 2;
            parameters[i] -= learningRate * (moments[i] / first) / (Math.sqrt(squares[i] / second) + epsilon);
        }
        return { loss: total / count, step: steps };
    }
    return { forward, step, values };
}
