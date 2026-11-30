import { createFullscreenTriangle, fullscreenVertex } from './screen-triangle.js';
import { tensorBatchSize } from './gpu-tensor.js';
const header = '#version 300 es\nprecision highp float;\nprecision highp int;\n';
export function evaluationSource(graph, stride, packed = true) {
    const { nodes } = graph;
    const names = ['a0'];
    const lines = [
        'uniform highp sampler2D neuralWeights;',
        packed
            ? 'vec4 weightGroup(int i) { return texelFetch(neuralWeights, ivec2(i % ' + stride + ', i / ' + stride + '), 0); }\n' +
                'float weight(int i) { return weightGroup(i / 4)[i % 4]; }'
            : 'float weight(int i) { return texelFetch(neuralWeights, ivec2(i % ' + stride + ', i / ' + stride + '), 0).r; }',
        'void evaluate(float a0[' + nodes[0].size + '], out float result[' + nodes[graph.output].size + ']) {',
    ];
    for (let index = 1; index < nodes.length; index++) {
        const node = nodes[index];
        const a = names[node.inputs[0]], b = names[node.inputs[1]];
        const inputSize = nodes[node.inputs[0]].size;
        const n = 'a' + index;
        if (node.kind === 'flatten' || node.kind === 'dropout') {
            names.push(a);
            continue;
        }
        names.push(n);
        lines.push('float ' + n + '[' + node.size + '];');
        switch (node.kind) {
            case 'add':
            case 'relu':
            case 'sigmoid': {
                const x = a + '[i]';
                const expr = node.kind === 'add' ? x + ' + ' + b + '[i]'
                    : node.kind === 'relu' ? 'max(0.0, ' + x + ')' : '1.0 / (1.0 + exp(-' + x + '))';
                lines.push('for (int i = 0; i < ' + node.size + '; ++i) ' + n + '[i] = ' + expr + ';');
                break;
            }
            case 'concat':
                lines.push('for (int i = 0; i < ' + inputSize + '; ++i) ' + n + '[i] = ' + a + '[i];');
                lines.push('for (int i = ' + inputSize + '; i < ' + node.size + '; ++i) ' + n + '[i] = ' + b + '[i - ' + inputSize + '];');
                break;
            case 'fourierFeatures': {
                const { frequencies, amplitude, bands } = node;
                lines.push('const float frequencies' + index + '[' + inputSize * bands + '] = float[](' +
                    frequencies.flat().map(value => value.toExponential()).join(', ') + ');', 'for (int i = 0; i < ' + inputSize * bands + '; ++i) {', '  float phase = ' + a + '[i / ' + bands + '] * frequencies' + index + '[i];', '  ' + n + '[i * 2] = ' + amplitude.toExponential() + ' * sin(phase);', '  ' + n + '[i * 2 + 1] = ' + amplitude.toExponential() + ' * cos(phase);', '}');
                break;
            }
            case 'rayBins': {
                const { bins } = node;
                lines.push('for (int i = 0; i < ' + node.size + '; ++i) ' + n + '[i] = 0.0;', 'for (int i = 0; i < ' + inputSize + '; ++i) {', '  float x = (clamp(' + a + '[i], -1.0, 1.0) + 1.0) * float(' + (bins - 1) + ') / 2.0;', '  int bin = min(int(floor(x)), ' + (bins - 2) + ');', '  float f = x - float(bin);', '  ' + n + '[i * ' + bins + ' + bin] = 1.0 - f;', '  ' + n + '[i * ' + bins + ' + bin + 1] = f;', '}');
                break;
            }
            case 'dense': {
                const { inputWidth, units, weights, bias } = node;
                const product = packed && inputWidth % 4 === 0 && weights % 4 === 0
                    ? [
                        '    for (int i = 0; i < ' + inputWidth + '; i += 4) {',
                        '      int t = r * ' + inputWidth + ' + i;',
                        '      vec4 x = vec4(' + a + '[t], ' + a + '[t + 1], ' + a + '[t + 2], ' + a + '[t + 3]);',
                        '      v += dot(x, weightGroup(' + weights / 4 + ' + j * ' + inputWidth / 4 + ' + i / 4));',
                        '    }',
                    ]
                    : ['    for (int i = 0; i < ' + inputWidth + '; ++i) v += ' + a + '[r * ' + inputWidth + ' + i] * weight(' + weights + ' + j * ' + inputWidth + ' + i);'];
                lines.push('for (int r = 0; r < ' + inputSize / inputWidth + '; ++r) {', '  for (int j = 0; j < ' + units + '; ++j) {', '    float v = ' + (bias === null ? '0.0' : 'weight(' + bias + ' + j)') + ';', ...product, '    ' + n + '[r * ' + units + ' + j] = v;', '  }', '}');
                break;
            }
            case 'layerNorm': {
                const { width, epsilon, scale, gain, bias } = node;
                const affine = gain === null || bias === null ? '' : ' * weight(' + gain + ' + i) + weight(' + bias + ' + i)';
                lines.push('for (int r = 0; r < ' + node.size + '; r += ' + width + ') {', '  float mean = 0.0, variance = 0.0;', '  for (int i = 0; i < ' + width + '; ++i) mean += ' + a + '[r + i] / float(' + width + ');', '  for (int i = 0; i < ' + width + '; ++i) {', '    float d = ' + a + '[r + i] - mean; variance += d * d / float(' + width + ');', '  }', '  float scale = inversesqrt(variance + ' + epsilon.toExponential() + ');', '  for (int i = 0; i < ' + width + '; ++i) ' + n + '[r + i] = (' + a + '[r + i] - mean) * scale * ' + scale.toExponential() + affine + ';', '}');
                break;
            }
            case 'softmax': {
                lines.push('for (int r = 0; r < ' + node.size + '; r += ' + node.width + ') {', '  float peak = ' + a + '[r], sum = 0.0;', '  for (int i = 1; i < ' + node.width + '; ++i) peak = max(peak, ' + a + '[r + i]);', '  for (int i = 0; i < ' + node.width + '; ++i) {', '    ' + n + '[r + i] = exp(' + a + '[r + i] - peak); sum += ' + n + '[r + i];', '  }', '  for (int i = 0; i < ' + node.width + '; ++i) ' + n + '[r + i] /= sum;', '}');
                break;
            }
            case 'scores':
            case 'mix': {
                const { heads, tokens, headWidth, scale } = node;
                const width = heads * headWidth;
                if (node.kind === 'mix')
                    lines.push('for (int i = 0; i < ' + node.size + '; ++i) ' + n + '[i] = 0.0;');
                lines.push('for (int h = 0; h < ' + heads + '; ++h) {', '  for (int q = 0; q < ' + tokens + '; ++q) {', '    for (int k = 0; k < ' + tokens + '; ++k) {', '      int p = (h * ' + tokens + ' + q) * ' + tokens + ' + k;', '      int i = q * ' + width + ' + h * ' + headWidth + ';', '      int j = k * ' + width + ' + h * ' + headWidth + ';');
                if (node.kind === 'scores') {
                    lines.push('      float sum = 0.0;', '      for (int d = 0; d < ' + headWidth + '; ++d) sum += ' + a + '[i + d] * ' + b + '[j + d];', '      ' + n + '[p] = sum * ' + scale.toExponential() + ';');
                }
                else {
                    lines.push('      for (int d = 0; d < ' + headWidth + '; ++d) ' + n + '[i + d] += ' + scale.toExponential() + ' * ' + a + '[p] * ' + b + '[j + d];');
                }
                lines.push('    }', '  }', '}');
                break;
            }
        }
    }
    lines.push('for (int i = 0; i < ' + nodes[graph.output].size + '; ++i) result[i] = ' + names[graph.output] + '[i];', '}');
    return lines.join('\n');
}
export function createWebGL(graph, gl) {
    const maxTexture = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    const stride = Math.min(maxTexture, 2048, Math.max(Math.ceil(graph.weightCount / 4), 1));
    const weightRows = Math.max(1, Math.ceil(graph.weightCount / (4 * stride)));
    if (weightRows > maxTexture)
        throw new Error('Model weights exceed WebGL texture capacity');
    const inputSize = graph.nodes[0].size;
    const outputSize = graph.nodes[graph.output].size;
    const outputWidth = Math.ceil(outputSize / 4);
    const shader = evaluationSource(graph, stride);
    const resources = new Set();
    const weightTexture = gl.createTexture();
    if (!weightTexture)
        throw new Error('Could not allocate model GPU resources');
    let triangle;
    try {
        triangle = createFullscreenTriangle(gl);
    }
    catch (error) {
        gl.deleteTexture(weightTexture);
        throw error;
    }
    let batchProgram;
    let disposed = false;
    let dirty = true;
    function ensureAlive() {
        if (disposed)
            throw new Error('The model has been disposed');
        if (gl.isContextLost())
            throw new Error('The WebGL context was lost');
    }
    function compile(fragment) {
        const program = gl.createProgram();
        if (!program)
            throw new Error('Could not create a shader program');
        const shaders = [];
        try {
            for (const [kind, source] of [[gl.VERTEX_SHADER, fullscreenVertex], [gl.FRAGMENT_SHADER, fragment]]) {
                const shader = gl.createShader(kind);
                if (!shader)
                    throw new Error('Could not allocate a shader');
                shaders.push(shader);
                gl.shaderSource(shader, source);
                gl.compileShader(shader);
                if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS))
                    throw new Error(gl.getShaderInfoLog(shader) || 'Shader compilation failed');
                gl.attachShader(program, shader);
            }
            gl.linkProgram(program);
            if (!gl.getProgramParameter(program, gl.LINK_STATUS))
                throw new Error(gl.getProgramInfoLog(program) || 'Shader linking failed');
            return program;
        }
        catch (error) {
            gl.deleteProgram(program);
            throw error;
        }
        finally {
            for (const stage of shaders)
                gl.deleteShader(stage);
        }
    }
    function withPixelBuffer(direction, run) {
        const pack = direction === 'pack';
        const target = pack ? gl.PIXEL_PACK_BUFFER : gl.PIXEL_UNPACK_BUFFER;
        const binding = pack ? gl.PIXEL_PACK_BUFFER_BINDING : gl.PIXEL_UNPACK_BUFFER_BINDING;
        const previous = gl.getParameter(binding);
        const rowLength = pack ? gl.PACK_ROW_LENGTH : gl.UNPACK_ROW_LENGTH;
        const skipRows = pack ? gl.PACK_SKIP_ROWS : gl.UNPACK_SKIP_ROWS;
        const skipPixels = pack ? gl.PACK_SKIP_PIXELS : gl.UNPACK_SKIP_PIXELS;
        const alignment = pack ? gl.PACK_ALIGNMENT : gl.UNPACK_ALIGNMENT;
        const fields = [[rowLength, 0], [skipRows, 0], [skipPixels, 0], [alignment, 4]];
        const saved = fields.map(([field]) => gl.getParameter(field));
        try {
            if (previous)
                gl.bindBuffer(target, null);
            fields.forEach(([field, value], index) => { if (saved[index] !== value)
                gl.pixelStorei(field, value); });
            return run();
        }
        finally {
            fields.forEach(([field, value], index) => { if (saved[index] !== value)
                gl.pixelStorei(field, saved[index]); });
            if (previous)
                gl.bindBuffer(target, previous);
        }
    }
    function textureData(texture, internal, format, width, height, data) {
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        withPixelBuffer('unpack', () => gl.texImage2D(gl.TEXTURE_2D, 0, internal, width, height, 0, format, gl.FLOAT, data));
    }
    function render(program, weights, framebuffer, width, height, setup) {
        ensureAlive();
        const previousProgram = gl.getParameter(gl.CURRENT_PROGRAM);
        const previousVao = gl.getParameter(gl.VERTEX_ARRAY_BINDING);
        const previousFramebuffer = gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING);
        const previousViewport = gl.getParameter(gl.VIEWPORT);
        const colorMask = gl.getParameter(gl.COLOR_WRITEMASK);
        const activeTexture = gl.getParameter(gl.ACTIVE_TEXTURE);
        const capabilities = [gl.BLEND, gl.DEPTH_TEST, gl.STENCIL_TEST, gl.SCISSOR_TEST, gl.CULL_FACE, gl.RASTERIZER_DISCARD, gl.DITHER];
        const enabled = capabilities.filter(flag => gl.isEnabled(flag));
        const textures = [gl.TEXTURE0, gl.TEXTURE1].map(unit => {
            gl.activeTexture(unit);
            return {
                texture: gl.getParameter(gl.TEXTURE_BINDING_2D),
                sampler: gl.getParameter(gl.SAMPLER_BINDING),
            };
        });
        try {
            for (const flag of enabled)
                gl.disable(flag);
            textures.forEach(({ sampler }, index) => { if (sampler)
                gl.bindSampler(index, null); });
            gl.colorMask(true, true, true, true);
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, weightTexture);
            if (dirty) {
                textureData(weightTexture, gl.RGBA32F, gl.RGBA, stride, weightRows, padded(weights, 4 * stride * weightRows));
                dirty = false;
            }
            gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, framebuffer);
            gl.viewport(0, 0, width, height);
            gl.useProgram(program);
            gl.bindVertexArray(triangle.vao);
            gl.uniform1i(gl.getUniformLocation(program, 'neuralWeights'), 0);
            setup();
            gl.drawArrays(gl.TRIANGLES, 0, 3);
        }
        finally {
            for (const flag of enabled)
                gl.enable(flag);
            gl.colorMask(colorMask[0], colorMask[1], colorMask[2], colorMask[3]);
            gl.useProgram(previousProgram);
            gl.bindVertexArray(previousVao);
            gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, previousFramebuffer);
            gl.viewport(previousViewport[0], previousViewport[1], previousViewport[2], previousViewport[3]);
            textures.forEach(({ texture, sampler }, index) => {
                gl.activeTexture(gl.TEXTURE0 + index);
                gl.bindTexture(gl.TEXTURE_2D, texture);
                if (sampler)
                    gl.bindSampler(index, sampler);
            });
            gl.activeTexture(activeTexture);
        }
    }
    function apply(input, weights) {
        ensureAlive();
        if (!gl.getExtension('EXT_color_buffer_float'))
            throw new Error('Tensor output requires EXT_color_buffer_float');
        const count = tensorBatchSize(graph, input, 0, gl);
        if (Math.max(count, inputSize, outputWidth) > maxTexture)
            throw new Error('Batch exceeds WebGL texture capacity');
        batchProgram ??= compile(header + shader + '\n' +
            'uniform highp sampler2D neuralInput;\nout vec4 pixel;\nvoid main() {\n' +
            '  int row = int(gl_FragCoord.y); float inputValues[' + inputSize + ']; float result[' + outputSize + '];\n' +
            '  for (int j = 0; j < ' + inputSize + '; ++j) inputValues[j] = texelFetch(neuralInput, ivec2(j / 4, row), 0)[j % 4];\n' +
            '  evaluate(inputValues, result);\n' +
            '  vec4 color = vec4(0.0); for (int j = 0; j < 4; ++j) { int i = int(gl_FragCoord.x) * 4 + j;\n' +
            '    if (i < ' + outputSize + ') color[j] = result[i]; }\n  pixel = color;\n}');
        const program = batchProgram;
        const framebuffer = gl.createFramebuffer();
        const inputTexture = 'texture' in input ? input.texture : gl.createTexture();
        const outputTexture = gl.createTexture();
        let released = false;
        function release() {
            if (released)
                return;
            released = true;
            resources.delete(release);
            gl.deleteFramebuffer(framebuffer);
            gl.deleteTexture(outputTexture);
        }
        try {
            if (!framebuffer || !inputTexture || !outputTexture)
                throw new Error('Could not allocate batch GPU buffers');
            render(program, weights, framebuffer, outputWidth, count, () => {
                gl.activeTexture(gl.TEXTURE1);
                textureData(outputTexture, gl.RGBA32F, gl.RGBA, outputWidth, count, null);
                gl.framebufferTexture2D(gl.DRAW_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, outputTexture, 0);
                if (gl.checkFramebufferStatus(gl.DRAW_FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE)
                    throw new Error('Tensor framebuffer is incomplete');
                if ('texture' in input) {
                    gl.bindTexture(gl.TEXTURE_2D, input.texture);
                }
                else {
                    const inputWidth = Math.ceil(inputSize / 4);
                    const data = new Float32Array(inputWidth * count * 4);
                    for (let row = 0; row < count; row++)
                        data.set(input.data.subarray(row * inputSize, (row + 1) * inputSize), row * inputWidth * 4);
                    textureData(inputTexture, gl.RGBA32F, gl.RGBA, inputWidth, count, data);
                }
                gl.uniform1i(gl.getUniformLocation(program, 'neuralInput'), 1);
            });
        }
        catch (error) {
            release();
            throw error;
        }
        finally {
            if (!('texture' in input))
                gl.deleteTexture(inputTexture);
        }
        resources.add(release);
        return {
            gl, width: outputWidth, height: count,
            get texture() {
                ensureAlive();
                if (released)
                    throw new Error('The GPU tensor has been disposed');
                return outputTexture;
            },
            shape: [count, ...graph.nodes[graph.output].shape],
            read() {
                ensureAlive();
                if (released)
                    throw new Error('The GPU tensor has been disposed');
                const previous = gl.getParameter(gl.READ_FRAMEBUFFER_BINDING);
                const pixels = new Float32Array(count * outputWidth * 4);
                try {
                    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, framebuffer);
                    withPixelBuffer('pack', () => gl.readPixels(0, 0, outputWidth, count, gl.RGBA, gl.FLOAT, pixels));
                }
                finally {
                    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, previous);
                }
                if (outputWidth * 4 === outputSize)
                    return pixels;
                const data = new Float32Array(count * outputSize);
                for (let row = 0; row < count; row++) {
                    const start = row * outputWidth * 4;
                    data.set(pixels.subarray(start, start + outputSize), row * outputSize);
                }
                return data;
            },
            dispose: release,
        };
    }
    function compileRayPass({ uniforms, inputGLSL }, weights) {
        ensureAlive();
        if (outputSize !== 4)
            throw new Error('A ray pass expects four output channels');
        const declarations = Object.entries(uniforms);
        for (const [name, type] of declarations) {
            if (!/^[a-zA-Z][a-zA-Z0-9_]*$/.test(name) || !['float', 'int', 'vec2', 'vec3', 'vec4'].includes(type)) {
                throw new Error('Invalid ray pass uniform ' + name);
            }
        }
        const program = compile(header + shader + '\n' + declarations.map(([name, type]) => 'uniform ' + type + ' ' + name + ';').join('\n') +
            '\n' + inputGLSL + '\nout vec4 pixel;\nvoid main() {\n  float ray[' + inputSize + '];\n' +
            '  if (!modelInput(ray)) { pixel = vec4(0.0); return; }\n' +
            '  float rgba[4]; evaluate(ray, rgba); pixel = vec4(rgba[0], rgba[1], rgba[2], rgba[3]);\n}');
        const locations = declarations.map(([name, kind]) => ({ name, kind, location: gl.getUniformLocation(program, name) }));
        let released = false;
        function release() {
            if (released)
                return;
            released = true;
            resources.delete(release);
            gl.deleteProgram(program);
        }
        resources.add(release);
        return {
            draw(values) {
                if (released)
                    throw new Error('The ray pass has been disposed');
                render(program, weights(), null, gl.drawingBufferWidth, gl.drawingBufferHeight, () => {
                    for (const { name, kind, location } of locations) {
                        const value = values[name];
                        if (kind === 'int' || kind === 'float') {
                            if (typeof value !== 'number' || !Number.isFinite(value) || (kind === 'int' && !Number.isInteger(value))) {
                                throw new Error('Expected a ' + kind + ' uniform for ' + name);
                            }
                            if (kind === 'int')
                                gl.uniform1i(location, value);
                            else
                                gl.uniform1f(location, value);
                        }
                        else {
                            const length = Number(kind.slice(3));
                            if (!value || typeof value === 'number' || value.length !== length || !value.every(Number.isFinite)) {
                                throw new Error('Expected a ' + kind + ' uniform for ' + name);
                            }
                            if (kind === 'vec2')
                                gl.uniform2f(location, value[0], value[1]);
                            else if (kind === 'vec3')
                                gl.uniform3f(location, value[0], value[1], value[2]);
                            else
                                gl.uniform4f(location, value[0], value[1], value[2], value[3]);
                        }
                    }
                });
            },
            dispose: release,
        };
    }
    return {
        apply,
        compileRayPass,
        invalidate() { dirty = true; },
        dispose() {
            if (disposed)
                return;
            disposed = true;
            for (const release of resources)
                release();
            gl.deleteProgram(batchProgram ?? null);
            gl.deleteTexture(weightTexture);
            triangle.dispose();
        },
    };
}
function padded(values, length) {
    if (values.length === length)
        return values;
    const result = new Float32Array(length);
    result.set(values);
    return result;
}
