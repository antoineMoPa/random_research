import { initialWeights } from './graph.js';
import { createFullscreenTriangle, fullscreenVertex } from './screen-triangle.js';
import { backwardKernel, floatLiteral, forwardKernel, parameterKernels } from './gpu-kernels.js';
import { batchSize } from './reference.js';
import { createGpuTensor, tensorBatchSize } from './gpu-tensor.js';
import { evaluationSource } from './webgl.js';
const header = '#version 300 es\nprecision highp float;\nprecision highp int;\n';
const trainingUniforms = ['batch', 'stepIndex', 'dropoutRate', 'eta', 'firstCorrection', 'secondCorrection'];
export function createGpuTraining(graph, gl, seed, capacity, loss, optimizer) {
    if (!gl.getExtension('EXT_color_buffer_float'))
        throw new Error('WebGL training requires EXT_color_buffer_float');
    const maxSize = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    const { nodes, output, parameters, weightCount } = graph;
    const features = nodes[0].size;
    const channels = nodes[output].size;
    if (!Number.isSafeInteger(capacity) || capacity < 1 || Math.max(capacity, ...nodes.map(node => node.size)) > maxSize) {
        throw new Error('Invalid WebGL training batch capacity');
    }
    if (loss === 'rgba' && (nodes[output].kind !== 'sigmoid' || channels !== 4 || nodes[output].shape.length !== 1)) {
        throw new Error('RGBA loss expects four sigmoid outputs');
    }
    const stride = Math.min(256, maxSize, Math.max(weightCount, 1));
    const weightRows = Math.max(1, Math.ceil(weightCount / stride));
    if (weightRows > maxSize)
        throw new Error('Model parameters exceed WebGL texture capacity');
    const release = new Set();
    const framebuffer = gl.createFramebuffer();
    if (!framebuffer)
        throw new Error('Could not allocate the WebGL training framebuffer');
    let triangle;
    try {
        triangle = createFullscreenTriangle(gl);
    }
    catch (error) {
        gl.deleteFramebuffer(framebuffer);
        throw error;
    }
    release.add(() => gl.deleteFramebuffer(framebuffer));
    release.add(triangle.dispose);
    let disposed = false;
    let steps = 0;
    let batch = capacity;
    let dropoutRate = -1;
    let learningRate = optimizer.learningRate;
    const lossCapacity = Math.min(2048, maxSize);
    let measured = 0;
    let drained = 0;
    const alive = () => {
        if (disposed)
            throw new Error('WebGL trainer has been disposed');
        if (gl.isContextLost())
            throw new Error('WebGL context was lost');
    };
    const dispose = () => {
        if (disposed)
            return;
        disposed = true;
        for (const run of release)
            run();
        release.clear();
    };
    function compile(fragment, names = []) {
        alive();
        const program = gl.createProgram();
        if (!program)
            throw new Error('Could not allocate a WebGL program');
        const shaders = [];
        try {
            for (const [kind, source] of [[gl.VERTEX_SHADER, fullscreenVertex], [gl.FRAGMENT_SHADER, fragment]]) {
                const shader = gl.createShader(kind);
                if (!shader)
                    throw new Error('Could not allocate a WebGL shader');
                shaders.push(shader);
                gl.shaderSource(shader, source);
                gl.compileShader(shader);
                if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS))
                    throw new Error(gl.getShaderInfoLog(shader) || 'WebGL shader failed');
                gl.attachShader(program, shader);
            }
            gl.linkProgram(program);
            if (!gl.getProgramParameter(program, gl.LINK_STATUS))
                throw new Error(gl.getProgramInfoLog(program) || 'WebGL program failed');
        }
        catch (error) {
            gl.deleteProgram(program);
            throw error;
        }
        finally {
            shaders.forEach(shader => gl.deleteShader(shader));
        }
        release.add(() => gl.deleteProgram(program));
        const samplers = [];
        for (const name of names) {
            const location = gl.getUniformLocation(program, name);
            if (location !== null)
                samplers.push([name, location]);
        }
        const uniforms = Object.fromEntries(trainingUniforms.map(name => [name, gl.getUniformLocation(program, name)]));
        return { program, samplers, uniforms };
    }
    function texture(width, height) {
        const texture = gl.createTexture();
        if (!texture)
            throw new Error('Could not allocate a WebGL texture');
        release.add(() => gl.deleteTexture(texture));
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, width, height);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        return { texture, width, height };
    }
    function write(target, pixels, height = target.height) {
        gl.bindTexture(gl.TEXTURE_2D, target.texture);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, target.width, height, gl.RGBA, gl.FLOAT, pixels);
    }
    function bindTarget(target, height = target?.height ?? gl.drawingBufferHeight) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, target ? framebuffer : null);
        if (target)
            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, target.texture, 0);
        gl.viewport(0, 0, target?.width ?? gl.drawingBufferWidth, height);
    }
    function readPixels(target, height = target.height, x = 0, width = target.width) {
        alive();
        const previous = gl.getParameter(gl.READ_FRAMEBUFFER_BINDING);
        const previousDraw = gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING);
        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
        try {
            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, target.texture, 0);
            gl.readBuffer(gl.COLOR_ATTACHMENT0);
            const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
            if (status !== gl.FRAMEBUFFER_COMPLETE) {
                throw new Error('The WebGL training readback framebuffer is incomplete (0x' + status.toString(16) + ')');
            }
            const values = new Float32Array(width * height * 4);
            gl.readPixels(x, 0, width, height, gl.RGBA, gl.FLOAT, values);
            return values;
        }
        finally {
            gl.bindFramebuffer(gl.FRAMEBUFFER, previousDraw);
            if (previous !== previousDraw)
                gl.bindFramebuffer(gl.READ_FRAMEBUFFER, previous);
        }
    }
    const read = (kind, tensor, column, row = 'row') => `sampleValue(${kind}${tensor}, ${column}, ${row})`;
    const value = (tensor, column) => read('v', tensor, column);
    const delta = (tensor, column) => read('g', tensor, column);
    const kernels = `
    uniform highp sampler2D neuralWeights;
    uniform int batch, stepIndex;
    uniform float dropoutRate;
    float sampleValue(sampler2D source, int i, int row) { return texelFetch(source, ivec2(i, row), 0).r; }
    vec4 weightState(int i) { return texelFetch(neuralWeights, ivec2(i % ${stride}, i / ${stride}), 0); }
    float weight(int i) { return weightState(i).r; }
    float mask(int i, int row, int node, float configuredRate) {
      float rate = dropoutRate < 0.0 ? configuredRate : dropoutRate;
      if (rate <= 0.0) return 1.0;
      uint x = uint(i + 1) * 747796405u ^ uint(row + 1) * 2891336453u ^
        uint(node + 1) * 277803737u ^ uint(stepIndex) * 1013904223u ^ ${seed >>> 0}u;
      x ^= x >> 16u; x *= 2246822519u; x ^= x >> 13u; x *= 3266489917u; x ^= x >> 16u;
      return float(x >> 8u) * (1.0 / 16777216.0) >= rate ? 1.0 / (1.0 - rate) : 0.0;
    }
  `;
    function compute(source) {
        const names = [...new Set(source.match(/\b(?:[vg]\d+|targetData|lossData)\b/g) ?? [])];
        const uniforms = names.map(name => `uniform highp sampler2D ${name};`).join('\n');
        return compile(header + kernels + uniforms + '\nout vec4 pixel;\n' + source, ['neuralWeights', ...names]);
    }
    const scalar = (body, functions = '') => compute(`
    ${functions}
    float calculate(int i, int row) { ${body} }
    void main() { pixel = vec4(calculate(int(gl_FragCoord.x), int(gl_FragCoord.y)), 0.0, 0.0, 1.0); }
  `);
    try {
        const values = [];
        for (const node of nodes) {
            values.push(node.kind === 'flatten' ? values[node.inputs[0]] : texture(node.size, capacity));
        }
        const gradients = nodes.map(node => texture(node.size, capacity));
        const target = texture(channels, capacity);
        const lossTexture = texture(channels, capacity);
        const reducedLoss = texture(lossCapacity, 1);
        let state = texture(stride, weightRows);
        let nextState = texture(stride, weightRows);
        const initial = initialWeights(graph, seed);
        const initialState = new Float32Array(stride * weightRows * 4);
        initial.forEach((weight, index) => { initialState[index * 4] = weight; });
        function prepare(pass, bindings = {}) {
            gl.useProgram(pass.program);
            gl.bindVertexArray(triangle.vao);
            gl.disable(gl.BLEND);
            gl.disable(gl.DITHER);
            gl.disable(gl.DEPTH_TEST);
            gl.disable(gl.CULL_FACE);
            gl.disable(gl.RASTERIZER_DISCARD);
            gl.colorMask(true, true, true, true);
            for (const [index, [name, location]] of pass.samplers.entries()) {
                gl.activeTexture(gl.TEXTURE0 + index);
                const texture = bindings[name] ?? (name === 'neuralWeights' ? state.texture :
                    name === 'targetData' ? target.texture : name === 'lossData' ? lossTexture.texture :
                        (name[0] === 'v' ? values : gradients)[Number(name.slice(1))].texture);
                gl.bindTexture(gl.TEXTURE_2D, texture);
                gl.uniform1i(location, index);
            }
        }
        function execute(pass, target, height = batch, column) {
            bindTarget(target, height);
            if (column !== undefined)
                gl.viewport(column, 0, 1, 1);
            prepare(pass);
            gl.disable(gl.SCISSOR_TEST);
            gl.uniform1i(pass.uniforms.batch, batch);
            gl.uniform1i(pass.uniforms.stepIndex, steps);
            gl.uniform1f(pass.uniforms.dropoutRate, dropoutRate);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
        }
        const forward = nodes.flatMap((node, index) => node.kind === 'input' || node.kind === 'flatten' ? [] :
            [{ pass: scalar(forwardKernel(node, nodes, value, index)), target: values[index] }]);
        const lossInput = loss === 'rgba' ? nodes[output].inputs[0] : output;
        const error = `(${value(output, 'i')} - sampleValue(targetData, i, row))`;
        const alpha = 'sampleValue(targetData, 3, row)';
        const seedGradient = scalar(loss === 'rgba'
            ? `float prediction = ${value(output, 'i')};
        return i == 3 ? ${error} : ${alpha} * ${error} * prediction * (1.0 - prediction);`
            : `return 2.0 * ${error} / float(${channels});`);
        const lossTerms = scalar(loss === 'rgba'
            ? `float logit = ${value(lossInput, 'i')};
        return i == 3 ? max(logit, 0.0) - ${alpha} * logit + log(1.0 + exp(-abs(logit))) :
          0.5 * ${alpha} * ${error} * ${error};`
            : `return ${error} * ${error} / float(${channels});`);
        const reduceLoss = scalar(`
      float total = 0.0;
      for (int b = 0; b < batch; ++b)
        for (int j = 0; j < ${channels}; ++j) total += sampleValue(lossData, j, b);
      return total / float(batch);
    `);
        const parents = nodes.map(() => []);
        const used = new Set();
        function reach(index) {
            if (used.has(index))
                return;
            used.add(index);
            nodes[index].inputs.forEach((source, input) => {
                parents[source].push({ child: index, input });
                reach(source);
            });
        }
        reach(lossInput);
        const backward = new Map();
        for (const index of [...used].sort((a, b) => b - a)) {
            if (index === lossInput || index === 0)
                continue;
            const contributions = parents[index].map(({ child, input }, position) => `float edge${position}(int i, int row) { ${backwardKernel(child, input, graph, value, delta)} }`);
            backward.set(index, scalar('return ' + contributions.map((_, i) => `edge${i}(i, row)`).join(' + ') + ';', contributions.join('\n')));
        }
        const parameterPasses = parameterKernels(graph, (node, col) => read('v', node, col, 'b'), (node, col) => read('g', node, col, 'b')).map(parameter => ({
            ...parameter, pass: compute(`
          uniform float eta, firstCorrection, secondCorrection;
          float parameterGradient(int i) { ${parameter.source} }
          void main() {
            int p = int(gl_FragCoord.y) * ${stride} + int(gl_FragCoord.x);
            vec4 before = weightState(p);
            float g = parameterGradient(p - ${parameter.offset});
            float m = ${floatLiteral(optimizer.beta1)} * before.g + ${floatLiteral(1 - optimizer.beta1)} * g;
            float v = ${floatLiteral(optimizer.beta2)} * before.b + ${floatLiteral(1 - optimizer.beta2)} * g * g;
            float after = before.r - eta * (m / firstCorrection) /
              (sqrt(v / secondCorrection) + ${floatLiteral(optimizer.epsilon)});
            pixel = vec4(after, m, v, 1.0);
          }
        `),
        }));
        if (parameterPasses.reduce((sum, parameter) => sum + parameter.size, 0) !== weightCount ||
            nodes.some((node, index) => !used.has(index) && (node.kind === 'dense' || (node.kind === 'layerNorm' && node.gain !== null)))) {
            throw new Error('Unsupported WebGL parameter graph');
        }
        function drawRange(start, size) {
            let remaining = size;
            let row = Math.floor(start / stride);
            const column = start % stride;
            if (column) {
                const length = Math.min(remaining, stride - column);
                gl.scissor(column, row++, length, 1);
                gl.drawArrays(gl.TRIANGLES, 0, 3);
                remaining -= length;
            }
            const rows = Math.floor(remaining / stride);
            if (rows) {
                gl.scissor(0, row, stride, rows);
                gl.drawArrays(gl.TRIANGLES, 0, 3);
                row += rows;
                remaining -= rows * stride;
            }
            if (remaining) {
                gl.scissor(0, row, remaining, 1);
                gl.drawArrays(gl.TRIANGLES, 0, 3);
            }
        }
        const unpackInput = compile(header + `
      uniform highp sampler2D source;
      out vec4 pixel;
      void main() {
        int i = int(gl_FragCoord.x), row = int(gl_FragCoord.y);
        pixel = vec4(texelFetch(source, ivec2(i / 4, row), 0)[i % 4], 0.0, 0.0, 1.0);
      }
    `, ['source']);
        function drawInput(input, target, count) {
            if ('texture' in input) {
                bindTarget(target, count);
                prepare(unpackInput, { source: input.texture });
                gl.disable(gl.SCISSOR_TEST);
                gl.drawArrays(gl.TRIANGLES, 0, 3);
                return;
            }
            const staging = target.staging ??= new Float32Array(target.width * target.height * 4);
            const pixels = staging.subarray(0, input.data.length * 4);
            input.data.forEach((sample, index) => { pixels[index * 4] = sample; });
            write(target, pixels, count);
        }
        let packedStep = -1;
        function reset() {
            alive();
            write(state, initialState);
            steps = 0;
            packedStep = -1;
            measured = drained = 0;
        }
        reset();
        const packedRows = Math.max(1, Math.ceil(weightCount / (stride * 4)));
        let packedState;
        let packPass;
        const evaluation = evaluationSource(graph, stride);
        function inferenceWeights() {
            alive();
            packedState ??= texture(stride, packedRows);
            packPass ??= compile(header + kernels + `
        out vec4 pixel;
        void main() {
          int i = 4 * (int(gl_FragCoord.x) + int(gl_FragCoord.y) * ${stride});
          pixel = vec4(i < ${weightCount} ? weight(i) : 0.0,
            i + 1 < ${weightCount} ? weight(i + 1) : 0.0,
            i + 2 < ${weightCount} ? weight(i + 2) : 0.0,
            i + 3 < ${weightCount} ? weight(i + 3) : 0.0);
        }
      `, ['neuralWeights']);
            if (packedStep !== steps) {
                execute(packPass, packedState, packedRows);
                packedStep = steps;
            }
            return packedState;
        }
        function buildInference(body) {
            return compile(header + evaluation + '\n' + body, ['neuralWeights']);
        }
        let packOutput, metricPass;
        function resultTensor(count, pass) {
            const tensor = createGpuTensor(gl, [count, ...nodes[output].shape], cleanup => release.delete(cleanup));
            release.add(tensor.dispose);
            gl.bindFramebuffer(gl.FRAMEBUFFER, tensor.framebuffer);
            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tensor.texture, 0);
            gl.viewport(0, 0, tensor.width, tensor.height);
            prepare(pass);
            gl.disable(gl.SCISSOR_TEST);
            gl.uniform1i(pass.uniforms.batch, batch);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            return tensor;
        }
        function forwardInput(input) {
            const count = tensorBatchSize(graph, input, 0, gl);
            if (count > capacity)
                throw new Error('Inference exceeds WebGL batch capacity');
            batch = count;
            dropoutRate = 0;
            drawInput(input, values[0], count);
            forward.forEach(({ pass, target }) => execute(pass, target, count));
            return count;
        }
        return {
            weightCount,
            get stepCount() { return steps; },
            reset,
            dispose,
            setLearningRate(rate) {
                if (!Number.isFinite(rate) || rate <= 0)
                    throw new Error('Learning rate must be positive');
                learningRate = rate;
            },
            step(inputs, targets, overrides = {}) {
                alive();
                batch = tensorBatchSize(graph, inputs, 0, gl);
                if (batch > capacity || tensorBatchSize(graph, targets, output, gl) !== batch)
                    throw new Error('Invalid WebGL training batch size');
                if ((!('texture' in inputs) && !inputs.data.every(Number.isFinite)) || (!('texture' in targets) && !targets.data.every(Number.isFinite)))
                    throw new Error('Training tensors must be finite');
                if (loss === 'rgba' && !('texture' in targets) && !targets.data.every(value => value >= 0 && value <= 1))
                    throw new Error('RGBA targets must be in [0, 1]');
                dropoutRate = overrides.dropoutRate ?? -1;
                if (overrides.dropoutRate !== undefined &&
                    (!Number.isFinite(dropoutRate) || dropoutRate < 0 || dropoutRate >= 1))
                    throw new Error('Dropout rate must be in [0, 1)');
                steps++;
                drawInput(inputs, values[0], batch);
                drawInput(targets, target, batch);
                forward.forEach(({ pass, target }) => execute(pass, target));
                if (overrides.measureLoss) {
                    execute(lossTerms, lossTexture);
                    execute(reduceLoss, reducedLoss, 1, measured++ % lossCapacity);
                }
                execute(seedGradient, gradients[lossInput]);
                for (const [index, pass] of backward)
                    execute(pass, gradients[index]);
                bindTarget(nextState);
                gl.enable(gl.SCISSOR_TEST);
                const first = 1 - optimizer.beta1 ** steps;
                const second = 1 - optimizer.beta2 ** steps;
                for (const { pass, offset, size } of parameterPasses) {
                    prepare(pass);
                    gl.uniform1i(pass.uniforms.batch, batch);
                    gl.uniform1f(pass.uniforms.eta, learningRate);
                    gl.uniform1f(pass.uniforms.firstCorrection, first);
                    gl.uniform1f(pass.uniforms.secondCorrection, second);
                    drawRange(offset, size);
                }
                gl.disable(gl.SCISSOR_TEST);
                gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                [state, nextState] = [nextState, state];
                return steps;
            },
            readLoss() {
                alive();
                if (!measured)
                    return undefined;
                return readPixels(reducedLoss, 1, (measured - 1) % lossCapacity, 1)[0];
            },
            drainLosses() {
                alive();
                const first = Math.max(drained, measured - lossCapacity);
                if (first === measured)
                    return [];
                const pixels = readPixels(reducedLoss, 1);
                drained = measured;
                return Array.from({ length: measured - first }, (_, i) => pixels[((first + i) % lossCapacity) * 4]);
            },
            fence() {
                alive();
                const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
                if (!sync)
                    throw new Error('Could not fence the WebGL training queue');
                gl.flush();
                const cleanup = () => gl.deleteSync(sync);
                release.add(cleanup);
                let lastPoll = performance.now(), waiting = 0;
                return () => {
                    if (!release.has(cleanup))
                        return true;
                    const now = performance.now();
                    // Hidden tabs and suspended event loops are not evidence of a GPU hang.
                    const hidden = typeof document !== 'undefined' && document.hidden;
                    const gap = now - lastPoll;
                    const elapsed = hidden || gap > 250 ? 0 : Math.max(0, gap);
                    lastPoll = now;
                    if (hidden && !gl.isContextLost())
                        return false;
                    const result = gl.clientWaitSync(sync, gl.SYNC_FLUSH_COMMANDS_BIT, 0);
                    if (result === gl.TIMEOUT_EXPIRED)
                        waiting += elapsed;
                    if (result === gl.TIMEOUT_EXPIRED && !gl.isContextLost() && waiting < 10000)
                        return false;
                    release.delete(cleanup);
                    cleanup();
                    if (gl.isContextLost())
                        throw new Error('WebGL context was lost');
                    if (result === gl.TIMEOUT_EXPIRED)
                        throw new Error('WebGL work did not complete within ten seconds of active polling');
                    if (result === gl.WAIT_FAILED)
                        throw new Error('WebGL training queue failed');
                    return true;
                };
            },
            /** Replace weights atomically and start a fresh Adam optimization run. */
            loadWeights(snapshot) {
                alive();
                const byName = new Map(snapshot.parameters.map(parameter => [parameter.name, parameter]));
                if (byName.size !== parameters.length || byName.size !== snapshot.parameters.length) {
                    throw new Error('Checkpoint parameter names do not match the model');
                }
                const pixels = new Float32Array(initialState.length);
                for (const { name, shape, offset, size } of parameters) {
                    const entry = byName.get(name);
                    if (!entry || entry.shape.length !== shape.length || entry.shape.some((value, i) => value !== shape[i])
                        || entry.data.length !== size || !entry.data.every(Number.isFinite)) {
                        throw new Error('Checkpoint parameter does not match ' + name);
                    }
                    entry.data.forEach((value, i) => { pixels[(offset + i) * 4] = value; });
                }
                write(state, pixels);
                steps = 0;
                packedStep = -1;
                measured = drained = 0;
            },
            snapshot() {
                alive();
                const data = readPixels(state);
                return { parameters: parameters.map(({ name, shape, offset, size }) => ({
                        name, shape: [...shape], data: Float32Array.from({ length: size }, (_, i) => data[(offset + i) * 4]),
                    })) };
            },
            inspect(input, { taps = Object.keys(graph.taps) } = {}) {
                alive();
                const count = batchSize(graph, input, 0);
                if (count > capacity)
                    throw new Error('Inspection exceeds WebGL batch capacity');
                for (const name of taps)
                    if (!Object.hasOwn(graph.taps, name))
                        throw new Error('Unknown saved tensor ' + name);
                dropoutRate = 0;
                drawInput(input, values[0], count);
                forward.forEach(({ pass, target }) => execute(pass, target, count));
                return Object.fromEntries(taps.map(name => {
                    const index = graph.taps[name];
                    const pixels = readPixels(values[index], count);
                    return [name, { shape: [count, ...nodes[index].shape],
                            data: Float32Array.from({ length: pixels.length / 4 }, (_, i) => pixels[i * 4]) }];
                }));
            },
            /** Owned packed output texture. No readback; valid until disposed or model disposal. */
            apply(input) {
                alive();
                const count = forwardInput(input);
                packOutput ??= compute(`
          void main() {
            int base = int(gl_FragCoord.x) * 4, row = int(gl_FragCoord.y);
            vec4 result = vec4(0.0);
            for (int c = 0; c < 4; ++c) if (base + c < ${channels}) result[c] = ${value(output, 'base + c')};
            pixel = result;
          }
        `);
                return resultTensor(count, packOutput);
            },
            /** Per-channel mean absolute errors reduced on GPU. Only result.read() downloads them. */
            measure(input, targets) {
                alive();
                const count = tensorBatchSize(graph, input, 0, gl);
                if (tensorBatchSize(graph, targets, output, gl) !== count)
                    throw new Error('Metric batch sizes must match');
                forwardInput(input);
                drawInput(targets, target, count);
                metricPass ??= compute(`
          void main() {
            int base = int(gl_FragCoord.x) * 4;
            vec4 result = vec4(0.0);
            for (int c = 0; c < 4; ++c) {
              int i = base + c;
              if (i >= ${channels}) continue;
              float total = 0.0;
              for (int row = 0; row < batch; ++row) total += abs(${value(output, 'i')} - sampleValue(targetData, i, row));
              result[c] = total / float(batch);
            }
            pixel = result;
          }
        `);
                return resultTensor(1, metricPass);
            },
            predict(input) {
                alive();
                const count = batchSize(graph, input, 0);
                if (count > capacity)
                    throw new Error('Prediction exceeds WebGL batch capacity');
                dropoutRate = 0;
                drawInput(input, values[0], count);
                forward.forEach(({ pass, target }) => execute(pass, target, count));
                const pixels = readPixels(values[output], count);
                return { shape: [count, ...nodes[output].shape],
                    data: Float32Array.from({ length: count * channels }, (_, i) => pixels[i * 4]) };
            },
            evaluator(prefix) {
                if (!/^[a-zA-Z][a-zA-Z0-9_]*$/.test(prefix))
                    throw new Error('Invalid evaluator prefix');
                const names = { neuralWeights: prefix + 'Weights', evaluate: prefix + 'Evaluate',
                    weight: prefix + 'Weight', weightGroup: prefix + 'WeightGroup' };
                const source = evaluation.replace(/\b(neuralWeights|evaluate|weight|weightGroup)\b/g, name => names[name]);
                return { source, weightsUniform: names.neuralWeights };
            },
            /** Model-owned texture for the current evaluator weights. Reused on subsequent calls. */
            evaluatorWeights() {
                return inferenceWeights().texture;
            },
            compileRayPass({ inputGLSL, uniforms, volumeSampler, evaluator }) {
                alive();
                if (channels !== 4)
                    throw new Error('Ray rendering needs four outputs');
                const declarations = Object.entries(uniforms);
                for (const [name, kind] of declarations) {
                    if (!/^[a-zA-Z][a-zA-Z0-9_]*$/.test(name) || !['float', 'int', 'vec2', 'vec3', 'vec4'].includes(kind)) {
                        throw new Error('Invalid ray pass uniform ' + name);
                    }
                }
                if (volumeSampler && (!/^[a-zA-Z][a-zA-Z0-9_]*$/.test(volumeSampler) || Object.hasOwn(uniforms, volumeSampler))) {
                    throw new Error('Invalid ray pass volume sampler');
                }
                const volumeDeclaration = volumeSampler ? `uniform highp sampler3D ${volumeSampler};\n` : '';
                const pass = buildInference(declarations.map(([name, kind]) => `uniform ${kind} ${name};`).join('\n') + '\n' +
                    volumeDeclaration + (evaluator?.source ?? '') + '\n' + inputGLSL + `
          out vec4 pixel;
          void main() {
            float inputValues[${features}], result[4];
            if (!modelInput(inputValues)) { pixel = vec4(0.0); return; }
            evaluate(inputValues, result);
            pixel = vec4(result[0], result[1], result[2], result[3]);
          }
        `);
                const locations = declarations.map(([name, kind]) => ({ name, kind, location: gl.getUniformLocation(pass.program, name) }));
                const volumeLocation = volumeSampler ? gl.getUniformLocation(pass.program, volumeSampler) : null;
                const evaluatorLocation = evaluator ? gl.getUniformLocation(pass.program, evaluator.weightsUniform) : null;
                return {
                    draw(values, options = {}) {
                        alive();
                        if (volumeSampler && !options.volume)
                            throw new Error('The ray pass needs a volume texture');
                        if (evaluator && !options.evaluatorWeights)
                            throw new Error('The ray pass needs evaluator weights');
                        const weights = inferenceWeights();
                        if (options.target) {
                            gl.bindFramebuffer(gl.FRAMEBUFFER, options.target.framebuffer);
                            gl.viewport(0, 0, options.target.width, options.target.height);
                        }
                        else {
                            bindTarget(null);
                        }
                        prepare(pass, { neuralWeights: weights.texture });
                        gl.disable(gl.SCISSOR_TEST);
                        if (options.viewport)
                            gl.viewport(...options.viewport);
                        if (options.scissor) {
                            gl.enable(gl.SCISSOR_TEST);
                            gl.scissor(...options.scissor);
                        }
                        if (volumeLocation) {
                            gl.activeTexture(gl.TEXTURE1);
                            gl.bindTexture(gl.TEXTURE_3D, options.volume);
                            gl.uniform1i(volumeLocation, 1);
                        }
                        if (evaluatorLocation) {
                            gl.activeTexture(gl.TEXTURE2);
                            gl.bindTexture(gl.TEXTURE_2D, options.evaluatorWeights);
                            gl.uniform1i(evaluatorLocation, 2);
                        }
                        if (options.blend) {
                            gl.enable(gl.BLEND);
                            gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
                        }
                        for (const { name, kind, location } of locations) {
                            const data = values[name];
                            if (typeof data === 'number') {
                                if (kind === 'int')
                                    gl.uniform1i(location, data);
                                else
                                    gl.uniform1f(location, data);
                            }
                            else if (kind === 'vec2')
                                gl.uniform2f(location, data[0], data[1]);
                            else if (kind === 'vec3')
                                gl.uniform3f(location, data[0], data[1], data[2]);
                            else
                                gl.uniform4f(location, data[0], data[1], data[2], data[3]);
                        }
                        gl.drawArrays(gl.TRIANGLES, 0, 3);
                        if (options.scissor)
                            gl.disable(gl.SCISSOR_TEST);
                        if (options.blend)
                            gl.disable(gl.BLEND);
                    },
                };
            },
            compileVolumeSampler(outputGLSL, { format = 'rgba8' } = {}) {
                alive();
                if (features !== 3)
                    throw new Error('Volume sampling needs three inputs');
                const pass = buildInference(`
          uniform float side, layer;
          ${outputGLSL}
          out vec4 pixel;
          void main() {
            vec3 point = vec3(gl_FragCoord.xy, layer + 0.5) * (2.0 / side) - 1.0;
            float inputValues[3] = float[](point.x, point.y, point.z);
            float result[${channels}];
            evaluate(inputValues, result);
            pixel = volumePixel(result);
          }
        `);
                const sideUniform = gl.getUniformLocation(pass.program, 'side');
                const layerUniform = gl.getUniformLocation(pass.program, 'layer');
                return (initialSide) => {
                    alive();
                    const maxSide = gl.getParameter(gl.MAX_3D_TEXTURE_SIZE);
                    const texture = gl.createTexture();
                    if (!texture)
                        throw new Error('Could not allocate a WebGL volume');
                    gl.bindTexture(gl.TEXTURE_3D, texture);
                    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
                    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
                    for (const parameter of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) {
                        gl.texParameteri(gl.TEXTURE_3D, parameter, gl.CLAMP_TO_EDGE);
                    }
                    const weights = gl.createTexture();
                    if (!weights) {
                        gl.deleteTexture(texture);
                        throw new Error('Could not allocate a WebGL volume model snapshot');
                    }
                    gl.bindTexture(gl.TEXTURE_2D, weights);
                    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, stride, packedRows);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
                    let side = 0;
                    function dispose() {
                        if (!release.delete(dispose))
                            return;
                        gl.deleteTexture(texture);
                        gl.deleteTexture(weights);
                    }
                    function refresh(size = side) {
                        alive();
                        if (!release.has(dispose))
                            throw new Error('Volume was disposed');
                        if (!Number.isSafeInteger(size) || size < 1 || size > maxSide)
                            throw new Error('Invalid WebGL volume size');
                        if (size !== side) {
                            const distanceOnly = format === 'r16f';
                            gl.bindTexture(gl.TEXTURE_3D, texture);
                            gl.texImage3D(gl.TEXTURE_3D, 0, distanceOnly ? gl.R16F : format === 'rgba16f' ? gl.RGBA16F : gl.RGBA8, size, size, size, 0, distanceOnly ? gl.RED : gl.RGBA, distanceOnly || format === 'rgba16f' ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE, null);
                            side = size;
                        }
                        // Freeze the weights on the GPU so training can continue between volume slices.
                        bindTarget(inferenceWeights());
                        gl.bindTexture(gl.TEXTURE_2D, weights);
                        gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, stride, packedRows);
                        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                    }
                    release.add(dispose);
                    try {
                        refresh(initialSide);
                    }
                    catch (error) {
                        dispose();
                        throw error;
                    }
                    return {
                        texture, weights, get side() { return side; }, refresh, dispose,
                        drawSlice(slice) {
                            alive();
                            if (!release.has(dispose))
                                throw new Error('Volume was disposed');
                            gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
                            gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, texture, 0, slice);
                            gl.viewport(0, 0, side, side);
                            prepare(pass, { neuralWeights: weights });
                            gl.disable(gl.SCISSOR_TEST);
                            gl.uniform1f(sideUniform, side);
                            gl.uniform1f(layerUniform, slice);
                            gl.drawArrays(gl.TRIANGLES, 0, 3);
                            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                        },
                    };
                };
            },
        };
    }
    catch (error) {
        dispose();
        throw error;
    }
}
