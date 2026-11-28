import { BINS, FOURIER_AMPLITUDE, FOURIER_DIRECTION_BANDS, FOURIER_POSITION_BANDS, HIDDEN_SIZE } from './network.mjs';
import { COMPONENTS, FRAME_RADIUS } from './rays.mjs';

const slots = COMPONENTS.length;
const features = slots * BINS;
const scores = slots * slots;
const textureWidth = 64;
const hiddenBiasColumn = features / 4;
const hiddenRayColumn = hiddenBiasColumn + 1;
const rawColumn = hiddenRayColumn + Math.ceil(slots / 4);
const scoreColumn = rawColumn + features / 4;
const outputRow = HIDDEN_SIZE;
const attentionRow = outputRow + Math.ceil(HIDDEN_SIZE / textureWidth);
const biasRow = attentionRow + BINS;
const secondRow = biasRow + 1;
const secondSkipColumn = HIDDEN_SIZE / 4;
const secondBiasColumn = secondSkipColumn + features / 4;
const textureHeight = secondRow + HIDDEN_SIZE;
const bandCount = FOURIER_POSITION_BANDS.length;

const vertexSource = `#version 300 es
void main() {
  vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}`;

const fragmentSource = `#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D weights;
uniform vec3 rayDirection;
uniform vec3 cameraRight;
uniform vec3 cameraUp;
uniform float gridSize;
uniform bool useAttention;
uniform bool useRaySkip;
uniform bool useSigmoid;
uniform bool useFourier;
uniform bool useSecondHidden;
out vec4 rgba;

const float positionBands[${bandCount}] = float[](${FOURIER_POSITION_BANDS.map(value => value.toFixed(1)).join(', ')});
const float directionBands[${bandCount}] = float[](${FOURIER_DIRECTION_BANDS.map(value => value.toFixed(1)).join(', ')});

vec4 weight(int x, int y) {
  return texelFetch(weights, ivec2(x, y), 0);
}

float attentionAt(int query, int key) {
  return weight(key / 4, ${attentionRow} + query)[key % 4];
}

void main() {
  vec2 offset = (gl_FragCoord.xy * (2.0 / gridSize) - 1.0) * ${FRAME_RADIUS};
  float depthSquared = 1.0 - dot(offset, offset);
  if (depthSquared < 0.0) {
    rgba = vec4(0.0);
    return;
  }
  vec3 entry = offset.x * cameraRight + offset.y * cameraUp - sqrt(depthSquared) * rayDirection;

  int bins[${slots}];
  float fractions[${slots}];
  vec4 fourierGroups[${features / 4}];
  for (int slot = 0; slot < ${slots}; slot++) {
    float value = slot < 3 ? entry[slot] : rayDirection[slot - 3];
    float coordinate = (clamp(value, -1.0, 1.0) + 1.0) * (float(${BINS} - 1) / 2.0);
    bins[slot] = min(int(floor(coordinate)), ${BINS} - 2);
    fractions[slot] = coordinate - float(bins[slot]);
    if (useFourier) {
      for (int group = 0; group < ${bandCount / 2}; group++) {
        int band = group * 2;
        vec2 bands = slot < 3 ? vec2(positionBands[band], positionBands[band + 1])
          : vec2(directionBands[band], directionBands[band + 1]);
        vec2 phase = (${Math.PI} * value) * bands;
        fourierGroups[slot * ${bandCount / 2} + group] = ${FOURIER_AMPLITUDE} *
          vec4(sin(phase.x), cos(phase.x), sin(phase.y), cos(phase.y));
      }
    }
  }

  vec4 logits = weight(0, ${biasRow});
  vec4 features[${features / 4}];
  vec4 scoreGroups[${scores / 4}];
  for (int q = 0; q < ${slots}; q++) {
    float mixed[${BINS}];
    for (int bin = 0; bin < ${BINS}; bin++) mixed[bin] = 0.0;
    int query = bins[q];
    float fq = fractions[q];
    mixed[query] = 1.0 - fq;
    mixed[query + 1] = fq;
    if (useAttention) {
      for (int k = 0; k < ${slots}; k++) {
        int key = bins[k];
        float fk = fractions[k];
        float score = mix(
          mix(attentionAt(query, key), attentionAt(query, key + 1), fk),
          mix(attentionAt(query + 1, key), attentionAt(query + 1, key + 1), fk),
          fq
        );
        mixed[key] += score * (1.0 - fk) / float(${slots});
        mixed[key + 1] += score * fk / float(${slots});
        int pair = q * ${slots} + k;
        scoreGroups[pair / 4][pair % 4] = score;
      }
    }

    float sum = 0.0, squares = 0.0;
    for (int bin = 0; bin < ${BINS}; bin++) {
      sum += mixed[bin];
      squares += mixed[bin] * mixed[bin];
    }
    float mean = sum / float(${BINS});
    float scale = inversesqrt(max(squares / float(${BINS}) - mean * mean, 0.0) + 0.00001) / sqrt(float(${BINS}));
    for (int group = 0; group < ${BINS / 4}; group++) {
      int b = group * 4;
      vec4 values = vec4(mixed[b], mixed[b + 1], mixed[b + 2], mixed[b + 3]);
      features[q * ${BINS / 4} + group] = (values - mean) * scale;
    }
  }

  vec4 firstHidden[${HIDDEN_SIZE / 4}];
  for (int unit = 0; unit < ${HIDDEN_SIZE}; unit++) {
    float activation = weight(${hiddenBiasColumn}, unit).r;
    for (int group = 0; group < ${features / 4}; group++) {
      activation += dot(weight(group, unit), features[group]);
    }
    if (useFourier) {
      for (int group = 0; group < ${features / 4}; group++) {
        activation += dot(weight(${rawColumn} + group, unit), fourierGroups[group]);
      }
    } else {
      for (int slot = 0; slot < ${slots}; slot++) {
        int index = slot * ${BINS} + bins[slot];
        int nextIndex = index + 1;
        float low = weight(${rawColumn} + index / 4, unit)[index % 4];
        float high = weight(${rawColumn} + nextIndex / 4, unit)[nextIndex % 4];
        activation += mix(low, high, fractions[slot]);
      }
    }
    if (useAttention) {
      for (int group = 0; group < ${scores / 4}; group++) {
        activation += dot(weight(${scoreColumn} + group, unit), scoreGroups[group]);
      }
    }
    if (useRaySkip) {
      activation += dot(weight(${hiddenRayColumn}, unit), vec4(entry, rayDirection.x));
      activation += dot(weight(${hiddenRayColumn + 1}, unit).xy, rayDirection.yz);
    }
    float hidden = useSigmoid ? 1.0 / (1.0 + exp(-activation)) : max(activation, 0.0);
    if (useSecondHidden) {
      firstHidden[unit / 4][unit % 4] = hidden;
    } else {
      logits += hidden * weight(unit % ${textureWidth}, ${outputRow} + unit / ${textureWidth});
    }
  }
  if (useSecondHidden) {
    for (int unit = 0; unit < ${HIDDEN_SIZE}; unit++) {
      int row = ${secondRow} + unit;
      float activation = weight(${secondBiasColumn}, row).r;
      for (int group = 0; group < ${HIDDEN_SIZE / 4}; group++) {
        activation += dot(weight(group, row), firstHidden[group]);
      }
      for (int group = 0; group < ${features / 4}; group++) {
        activation += dot(weight(${secondSkipColumn} + group, row), fourierGroups[group]);
      }
      logits += max(activation, 0.0) * weight(unit % ${textureWidth}, ${outputRow} + unit / ${textureWidth});
    }
  }
  rgba = 1.0 / (1.0 + exp(-logits));
}
`;

export function createShaderPreview(canvas) {
  const gl = canvas.getContext('webgl2', {
    alpha: true, premultipliedAlpha: false, antialias: false, depth: false, preserveDrawingBuffer: true,
  });
  if (!gl) throw new Error('WebGL 2 is required for the neural preview.');

  function compile(type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    return shader;
  }
  const vertex = compile(gl.VERTEX_SHADER, vertexSource);
  const fragment = compile(gl.FRAGMENT_SHADER, fragmentSource);
  const program = gl.createProgram();
  gl.attachShader(program, vertex);
  gl.attachShader(program, fragment);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  gl.deleteShader(vertex);
  gl.deleteShader(fragment);
  gl.useProgram(program);
  gl.bindVertexArray(gl.createVertexArray());
  const uniforms = Object.fromEntries(['rayDirection', 'cameraRight', 'cameraUp', 'gridSize',
    'useAttention', 'useRaySkip', 'useSigmoid', 'useFourier', 'useSecondHidden'].map(name =>
    [name, gl.getUniformLocation(program, name)]));

  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, textureWidth, textureHeight);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  const packed = new Float32Array(textureWidth * textureHeight * 4);
  const address = (x, y) => (y * textureWidth + x) * 4;
  let attention;

  function upload(weights, variant) {
    attention = weights.attention;
    gl.uniform1i(uniforms.useAttention, variant.attention);
    gl.uniform1i(uniforms.useRaySkip, variant.raySkip);
    gl.uniform1i(uniforms.useSigmoid, variant.sigmoid);
    gl.uniform1i(uniforms.useFourier, Boolean(variant.fourier));
    gl.uniform1i(uniforms.useSecondHidden, Boolean(variant.secondHidden));
    for (let unit = 0; unit < HIDDEN_SIZE; unit++) {
      packed.set(weights.hidden.subarray(unit * features, (unit + 1) * features), address(0, unit));
      packed[address(hiddenBiasColumn, unit)] = weights.hiddenBias[unit];
      packed.set(weights.rawSkip.subarray(unit * features, (unit + 1) * features), address(rawColumn, unit));
      if (weights.scoreSkip) {
        packed.set(weights.scoreSkip.subarray(unit * scores, (unit + 1) * scores), address(scoreColumn, unit));
      }
      if (weights.hiddenRay) {
        packed.set(weights.hiddenRay.subarray(unit * slots, (unit + 1) * slots), address(hiddenRayColumn, unit));
      }
      if (weights.secondDense) {
        const row = secondRow + unit;
        packed.set(weights.secondDense.subarray(unit * HIDDEN_SIZE, (unit + 1) * HIDDEN_SIZE), address(0, row));
        packed.set(weights.secondSkip.subarray(unit * features, (unit + 1) * features), address(secondSkipColumn, row));
        packed[address(secondBiasColumn, row)] = weights.secondBias[unit];
      }
    }
    if (attention) {
      for (let bin = 0; bin < BINS; bin++) {
        packed.set(attention.subarray(bin * BINS, (bin + 1) * BINS), address(0, attentionRow + bin));
      }
    }
    packed.set(weights.outputBias, address(0, biasRow));
    for (let channel = 0; channel < 4; channel++) {
      for (let unit = 0; unit < HIDDEN_SIZE; unit++) {
        const row = outputRow + Math.floor(unit / textureWidth);
        packed[address(unit % textureWidth, row) + channel] = weights.output[channel * HIDDEN_SIZE + unit];
      }
    }
    const rows = weights.secondDense ? textureHeight : secondRow;
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, textureWidth, rows, gl.RGBA, gl.FLOAT, packed);
  }

  function draw({ direction, right, up }, size) {
    if (canvas.width !== size) {
      canvas.width = canvas.height = size;
      gl.viewport(0, 0, size, size);
      gl.uniform1f(uniforms.gridSize, size);
    }
    gl.uniform3fv(uniforms.rayDirection, direction);
    gl.uniform3fv(uniforms.cameraRight, right);
    gl.uniform3fv(uniforms.cameraUp, up);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  function readPixels() {
    const pixels = new Uint8Array(canvas.width * canvas.height * 4);
    gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    return pixels;
  }

  function inspect(ray) {
    if (!attention) return undefined;
    const encoded = Array.from(ray, value => {
      const position = (Math.max(-1, Math.min(1, value)) + 1) * (BINS - 1) / 2;
      const bin = Math.min(Math.floor(position), BINS - 2);
      return [bin, position - bin];
    });
    return encoded.flatMap(([q, fq]) => encoded.map(([k, fk]) => {
      const index = q * BINS + k;
      return (1 - fq) * ((1 - fk) * attention[index] + fk * attention[index + 1]) +
        fq * ((1 - fk) * attention[index + BINS] + fk * attention[index + BINS + 1]);
    }));
  }

  gl.uniform1f(uniforms.gridSize, canvas.width);
  return { upload, draw, readPixels, inspect };
}
