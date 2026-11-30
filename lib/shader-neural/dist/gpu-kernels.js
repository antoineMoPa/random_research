export const floatLiteral = (value) => value.toExponential();
export function forwardKernel(node, nodes, read, index) {
    const [source, other] = node.inputs;
    const a = (column) => read(source, column);
    const b = (column) => read(other, column);
    switch (node.kind) {
        case 'flatten': return `return ${a('i')};`;
        case 'add': return `return ${a('i')} + ${b('i')};`;
        case 'concat': return `return i < ${nodes[source].size} ? ${a('i')} : ${b(`i - ${nodes[source].size}`)};`;
        case 'relu': return `return max(0.0, ${a('i')});`;
        case 'sigmoid': return `return 1.0 / (1.0 + exp(-${a('i')}));`;
        case 'dropout': return `return ${a('i')} * mask(i, row, ${index}, ${floatLiteral(node.rate)});`;
        case 'fourierFeatures':
            return `
        const float frequencies[${node.frequencies.length * node.bands}] = float[](${node.frequencies.flat().map(floatLiteral).join(', ')});
        float phase = ${a(`i / ${node.bands * 2}`)} * frequencies[i / 2];
        return ${floatLiteral(node.amplitude)} * (i % 2 == 0 ? sin(phase) : cos(phase));
      `;
        case 'rayBins':
            return `
        float point = (clamp(${a(`i / ${node.bins}`)}, -1.0, 1.0) + 1.0) * ${floatLiteral((node.bins - 1) / 2)};
        return max(0.0, 1.0 - abs(point - float(i % ${node.bins})));
      `;
        case 'dense':
            return `
        int inputIndex = (i / ${node.units}) * ${node.inputWidth};
        int unit = i % ${node.units};
        float result = ${node.bias === null ? '0.0' : `weight(${node.bias} + unit)`};
        for (int j = 0; j < ${node.inputWidth}; ++j) result += ${a('inputIndex + j')} * weight(${node.weights} + unit * ${node.inputWidth} + j);
        return result;
      `;
        case 'layerNorm':
            return `${layerNormStats(node, a)}
        return (${a('i')} - mean) * inverse * ${floatLiteral(node.scale)}
          ${node.gain === null ? '' : `* weight(${node.gain} + i % ${node.width}) + weight(${node.bias} + i % ${node.width})`};
      `;
        case 'softmax':
            return `
        int start = i / ${node.width} * ${node.width};
        float peak = ${a('start')};
        for (int j = 1; j < ${node.width}; ++j) peak = max(peak, ${a('start + j')});
        float sum = 0.0;
        for (int j = 0; j < ${node.width}; ++j) sum += exp(${a('start + j')} - peak);
        return exp(${a('i')} - peak) / sum;
      `;
        case 'scores': {
            const { tokens, heads, headWidth, scale } = node;
            const width = heads * headWidth;
            return `
        int head = i / ${tokens * tokens};
        int query = (i / ${tokens} % ${tokens}) * ${width} + head * ${headWidth};
        int key = i % ${tokens} * ${width} + head * ${headWidth};
        float dotProduct = 0.0;
        for (int j = 0; j < ${headWidth}; ++j) dotProduct += ${a('query + j')} * ${b('key + j')};
        return dotProduct * ${floatLiteral(scale)};
      `;
        }
        case 'mix': {
            const { tokens, heads, headWidth, scale } = node;
            const width = heads * headWidth;
            return `
        int feature = i % ${width};
        int score = (feature / ${headWidth} * ${tokens} + i / ${width}) * ${tokens};
        float result = 0.0;
        for (int k = 0; k < ${tokens}; ++k) result += ${a('score + k')} * ${b(`k * ${width} + feature`)};
        return result * ${floatLiteral(scale)};
      `;
        }
        default: throw new Error('Unsupported WebGL layer: ' + node.kind);
    }
}
function layerNormStats(node, read) {
    return `
    int start = i / ${node.width} * ${node.width};
    float mean = 0.0;
    for (int j = 0; j < ${node.width}; ++j) mean += ${read('start + j')} / float(${node.width});
    float variance = 0.0;
    for (int j = 0; j < ${node.width}; ++j) {
      float centered = ${read('start + j')} - mean;
      variance += centered * centered / float(${node.width});
    }
    float inverse = inversesqrt(variance + ${floatLiteral(node.epsilon)});
  `;
}
export function backwardKernel(child, input, graph, read, gradient) {
    const node = graph.nodes[child];
    const [source, other] = node.inputs;
    const a = (column) => read(source, column);
    const b = (column) => read(other, column);
    const output = (column) => read(child, column);
    const g = (column) => gradient(child, column);
    switch (node.kind) {
        case 'flatten':
        case 'add': return `return ${g('i')};`;
        case 'concat': return `return ${g(input === 0 ? 'i' : `i + ${graph.nodes[source].size}`)};`;
        case 'relu': return `return ${a('i')} > 0.0 ? ${g('i')} : 0.0;`;
        case 'sigmoid': return `float value = ${output('i')}; return ${g('i')} * value * (1.0 - value);`;
        case 'dropout': return `return ${g('i')} * mask(i, row, ${child}, ${floatLiteral(node.rate)});`;
        case 'fourierFeatures':
            return `
        const float frequencies[${node.frequencies.length * node.bands}] = float[](${node.frequencies.flat().map(floatLiteral).join(', ')});
        float result = 0.0;
        for (int band = 0; band < ${node.bands}; ++band) {
          int pair = i * ${node.bands} + band;
          float radians = frequencies[pair];
          float phase = ${a('i')} * radians;
          result += radians * (cos(phase) * ${g('pair * 2')} - sin(phase) * ${g('pair * 2 + 1')});
        }
        return ${floatLiteral(node.amplitude)} * result;
      `;
        case 'rayBins':
            return `
        float coordinate = ${a('i')};
        if (coordinate < -1.0 || coordinate > 1.0) return 0.0;
        float point = (coordinate + 1.0) * ${floatLiteral((node.bins - 1) / 2)};
        int bin = i * ${node.bins} + min(int(floor(point)), ${node.bins - 2});
        return (${g('bin + 1')} - ${g('bin')}) * ${floatLiteral((node.bins - 1) / 2)};
      `;
        case 'dense':
            return `
        int inputIndex = i % ${node.inputWidth};
        int start = (i / ${node.inputWidth}) * ${node.units};
        float result = 0.0;
        for (int j = 0; j < ${node.units}; ++j) result += ${g('start + j')} * weight(${node.weights} + j * ${node.inputWidth} + inputIndex);
        return result;
      `;
        case 'layerNorm': {
            const gain = (channel) => node.gain === null ? '1.0' : `weight(${node.gain} + ${channel})`;
            return `${layerNormStats(node, a)}
        float meanGradient = 0.0, correlation = 0.0;
        for (int j = 0; j < ${node.width}; ++j) {
          float delta = ${g('start + j')} * ${gain('j')};
          meanGradient += delta;
          correlation += delta * (${a('start + j')} - mean) * inverse;
        }
        float delta = ${g('i')} * ${gain(`i % ${node.width}`)};
        return ${floatLiteral(node.scale)} * inverse *
          (delta - (meanGradient + (${a('i')} - mean) * inverse * correlation) / float(${node.width}));
      `;
        }
        case 'softmax':
            return `
        int start = i / ${node.width} * ${node.width};
        float weighted = 0.0;
        for (int j = 0; j < ${node.width}; ++j) weighted += ${output('start + j')} * ${g('start + j')};
        return ${output('i')} * (${g('i')} - weighted);
      `;
        case 'scores': {
            const { tokens, heads, headWidth, scale } = node;
            const width = heads * headWidth;
            return `
        int feature = i % ${width};
        int head = feature / ${headWidth};
        int token = i / ${width};
        float result = 0.0;
        for (int k = 0; k < ${tokens}; ++k) {
          int score = (head * ${tokens} + ${input === 0 ? 'token' : 'k'}) * ${tokens} + ${input === 0 ? 'k' : 'token'};
          result += ${g('score')} * ${input === 0 ? b(`k * ${width} + feature`) : a(`k * ${width} + feature`)};
        }
        return result * ${floatLiteral(scale)};
      `;
        }
        case 'mix': {
            const { tokens, heads, headWidth, scale } = node;
            const width = heads * headWidth;
            return input === 0 ? `
        int feature = i / ${tokens * tokens} * ${headWidth};
        int query = (i / ${tokens} % ${tokens}) * ${width} + feature;
        int key = i % ${tokens} * ${width} + feature;
        float result = 0.0;
        for (int j = 0; j < ${headWidth}; ++j) result += ${g('query + j')} * ${b('key + j')};
        return result * ${floatLiteral(scale)};
      ` : `
        int feature = i % ${width};
        int head = feature / ${headWidth};
        int token = i / ${width};
        float result = 0.0;
        for (int q = 0; q < ${tokens}; ++q) {
          int score = (head * ${tokens} + q) * ${tokens} + token;
          result += ${a('score')} * ${g(`q * ${width} + feature`)};
        }
        return result * ${floatLiteral(scale)};
      `;
        }
        default: throw new Error('Unsupported WebGL gradient: ' + node.kind);
    }
}
export function parameterKernels(graph, read, gradient) {
    const kernels = [];
    for (const [index, node] of graph.nodes.entries()) {
        const a = (column) => read(node.inputs[0], column);
        const g = (column) => gradient(index, column);
        if (node.kind === 'dense') {
            const rows = node.size / node.units;
            kernels.push({
                offset: node.weights, size: node.inputWidth * node.units, source: `
          int unit = i / ${node.inputWidth};
          int inputIndex = i % ${node.inputWidth};
          float result = 0.0;
          for (int b = 0; b < batch; ++b) {
            for (int r = 0; r < ${rows}; ++r) {
              result += ${a(`r * ${node.inputWidth} + inputIndex`)} * ${g(`r * ${node.units} + unit`)};
            }
          }
          return result / float(batch);
        `,
            });
            if (node.bias !== null)
                kernels.push({
                    offset: node.bias, size: node.units, source: `
          float result = 0.0;
          for (int b = 0; b < batch; ++b) {
            for (int r = 0; r < ${rows}; ++r) result += ${g(`r * ${node.units} + i`)};
          }
          return result / float(batch);
        `,
                });
        }
        if (node.kind === 'layerNorm' && node.gain !== null && node.bias !== null) {
            const rows = node.size / node.width;
            // Affine LayerNorm parameters are shared by all rows.
            kernels.push({
                offset: node.gain, size: node.width, source: `
          float result = 0.0;
          for (int b = 0; b < batch; ++b) {
            for (int r = 0; r < ${rows}; ++r) {
              int start = r * ${node.width};
              float mean = 0.0, variance = 0.0;
              for (int j = 0; j < ${node.width}; ++j) mean += ${a('start + j')} / float(${node.width});
              for (int j = 0; j < ${node.width}; ++j) {
                float centered = ${a('start + j')} - mean;
                variance += centered * centered / float(${node.width});
              }
              result += ${g('start + i')} * (${a('start + i')} - mean) *
                inversesqrt(variance + ${floatLiteral(node.epsilon)}) * ${floatLiteral(node.scale)};
            }
          }
          return result / float(batch);
        `,
            }, {
                offset: node.bias, size: node.width, source: `
          float result = 0.0;
          for (int b = 0; b < batch; ++b) {
            for (int r = 0; r < ${rows}; ++r) result += ${g(`r * ${node.width} + i`)};
          }
          return result / float(batch);
        `,
            });
        }
    }
    return kernels;
}
