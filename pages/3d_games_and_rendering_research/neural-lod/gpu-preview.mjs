import { trackWebGLContext } from '../../../lib/webgl-context-log.mjs?v=3';
import {
  ACTIVATION, ATTENTION_SIZES, BINS, DEFAULT_HIDDEN_SIZE, FOURIER_AMPLITUDE,
  FOURIER_DIRECTION_BANDS, FOURIER_POSITION_BANDS, PARALLEL_ATTENTION_HEADS, attentionShape,
} from './network.mjs?v=11';
import { COMPONENTS, FRAME_RADIUS, RAY_ENCODING } from './rays.mjs?v=10';

const slots = COMPONENTS.length;
const features = slots * BINS;
const maxAttentionSize = Math.max(...ATTENTION_SIZES);
const maxAttentionGroups = maxAttentionSize / 4;
const scoresPerHead = slots * slots;
const maxScoreGroups = PARALLEL_ATTENTION_HEADS * scoresPerHead / 4;
const hiddenBiasColumn = features / 4;
const hiddenRayColumn = hiddenBiasColumn + 1;
const rawColumn = hiddenRayColumn + Math.ceil(slots / 4);
const scoreColumn = rawColumn + features / 4;
function shaderLayout(hiddenSize) {
  const secondSkipColumn = hiddenSize / 4;
  const secondBiasColumn = secondSkipColumn + features / 4;
  const textureWidth = Math.max(scoreColumn + maxScoreGroups, secondBiasColumn + 1);
  const outputRow = hiddenSize;
  const attentionRow = outputRow + Math.ceil(hiddenSize / textureWidth);
  const biasRow = attentionRow + Math.max(4 * BINS, PARALLEL_ATTENTION_HEADS * maxAttentionSize);
  const secondRow = biasRow + 1;
  const textureHeight = secondRow + hiddenSize;
  return { textureWidth, outputRow, attentionRow, biasRow, secondRow, secondSkipColumn, secondBiasColumn, textureHeight };
}

const bandCount = FOURIER_POSITION_BANDS.length;

const vertexSource = `#version 300 es
void main() {
  vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}`;

function fragmentSource(hiddenSize, layout) {
  const { textureWidth, outputRow, attentionRow, biasRow, secondRow, secondSkipColumn, secondBiasColumn } = layout;
  const hiddenGroups = hiddenSize / 4;
  return `#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D weights;
uniform vec3 rayDirection;
uniform vec3 cameraRight;
uniform vec3 cameraUp;
uniform float gridSize;
uniform int rayEncoding;
uniform int attentionHeads;
uniform bool scaledAttention;
uniform bool projectedAttention;
uniform int attentionSize;
uniform bool useRaySkip;
uniform int hiddenActivation;
uniform bool useFourier;
uniform bool useSecondHidden;
uniform bool inputSkipToSecond;
out vec4 rgba;

const float positionBands[${bandCount}] = float[](${FOURIER_POSITION_BANDS.map(value => value.toFixed(1)).join(', ')});
const float directionBands[${bandCount}] = float[](${FOURIER_DIRECTION_BANDS.map(value => value.toFixed(1)).join(', ')});

vec4 weight(int x, int y) {
  return texelFetch(weights, ivec2(x, y), 0);
}

float attentionAt(int headRow, int query, int key) {
  return weight(key / 4, headRow + query)[key % 4];
}

float activateHidden(float value) {
  if (hiddenActivation == ${ACTIVATION.SOFTMAX}) return value;
  if (hiddenActivation == ${ACTIVATION.SIGMOID}) return 1.0 / (1.0 + exp(-value));
  return max(value, 0.0);
}

void softmaxHidden(inout vec4 units[${hiddenGroups}]) {
  vec4 peaks = units[0];
  for (int group = 1; group < ${hiddenGroups}; group++) peaks = max(peaks, units[group]);
  float largest = max(max(peaks.x, peaks.y), max(peaks.z, peaks.w));
  vec4 totals = vec4(0.0);
  for (int group = 0; group < ${hiddenGroups}; group++) {
    units[group] = exp(units[group] - largest);
    totals += units[group];
  }
  float total = dot(totals, vec4(1.0));
  for (int group = 0; group < ${hiddenGroups}; group++) units[group] /= total;
}

vec4 projectHidden(int unit, float value) {
  return value * weight(unit % ${textureWidth}, ${outputRow} + unit / ${textureWidth});
}

vec4 projectSoftmax(inout vec4 units[${hiddenGroups}]) {
  softmaxHidden(units);
  vec4 result = vec4(0.0);
  for (int unit = 0; unit < ${hiddenSize}; unit++) result += projectHidden(unit, units[unit / 4][unit % 4]);
  return result;
}

float applyInputSkip(float activation, int unit, int bins[${slots}], float fractions[${slots}],
                     vec4 fourierGroups[${features / 4}]) {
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
  return activation;
}

void main() {
  vec2 offset = (gl_FragCoord.xy * (2.0 / gridSize) - 1.0) * ${FRAME_RADIUS};
  float depthSquared = 1.0 - dot(offset, offset);
  if (depthSquared < 0.0) {
    rgba = vec4(0.0);
    return;
  }
  vec3 entry = offset.x * cameraRight + offset.y * cameraUp - sqrt(depthSquared) * rayDirection;
  vec3 positionInput = rayEncoding == ${RAY_ENCODING.SPHERE_ENTRY} ? entry : vec3(offset, 0.0);
  vec3 directionInput = rayEncoding == ${RAY_ENCODING.IMAGE_PLANE} ? vec3(0.0) : rayDirection;

  int bins[${slots}];
  float fractions[${slots}];
  int attentionBins[${slots}];
  float attentionFractions[${slots}];
  vec4 fourierGroups[${features / 4}];
  for (int slot = 0; slot < ${slots}; slot++) {
    float value = slot < 3 ? positionInput[slot] : directionInput[slot - 3];
    float position = (clamp(value, -1.0, 1.0) + 1.0) / 2.0;
    float coordinate = position * float(${BINS} - 1);
    bins[slot] = min(int(floor(coordinate)), ${BINS} - 2);
    fractions[slot] = coordinate - float(bins[slot]);
    if (attentionHeads > 0) {
      float attentionPosition = position * float(attentionSize - 1);
      attentionBins[slot] = min(int(floor(attentionPosition)), attentionSize - 2);
      attentionFractions[slot] = attentionPosition - float(attentionBins[slot]);
    }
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
  vec4 scoreGroups[${maxScoreGroups}];
  int attentionGroups = attentionSize / 4;
  vec4 queries[${slots * maxAttentionGroups}];
  vec4 keys[${slots * maxAttentionGroups}];
  vec4 values[${slots * maxAttentionGroups}];
  if (projectedAttention) {
    for (int slot = 0; slot < ${slots}; slot++) {
      int row = ${attentionRow} + bins[slot];
      float fraction = fractions[slot];
      for (int group = 0; group < attentionGroups; group++) {
        int index = slot * ${maxAttentionGroups} + group;
        queries[index] = mix(weight(group, row), weight(group, row + 1), fraction);
        keys[index] = mix(weight(group, row + ${BINS}), weight(group, row + ${BINS} + 1), fraction);
        values[index] = mix(weight(group, row + ${2 * BINS}), weight(group, row + ${2 * BINS} + 1), fraction);
      }
    }
  }
  float scoreScale = scaledAttention ? inversesqrt(float(attentionSize)) : 1.0;
  float valueGain = (scaledAttention ? 1.0 : 1.0 / float(${slots})) / float(max(1, attentionHeads));
  for (int q = 0; q < ${slots}; q++) {
    float mixed[${BINS}];
    for (int bin = 0; bin < ${BINS}; bin++) mixed[bin] = 0.0;
    int query = bins[q];
    float fq = fractions[q];
    mixed[query] = 1.0 - fq;
    mixed[query + 1] = fq;
    for (int head = 0; head < attentionHeads; head++) {
      int headRow = ${attentionRow} + head * attentionSize;
      int queryBin = attentionBins[q];
      float aq = attentionFractions[q];
      float row[${slots}];
      float peak = -3.402823466e+38;
      for (int k = 0; k < ${slots}; k++) {
        int keyBin = attentionBins[k];
        float ak = attentionFractions[k];
        float score = 0.0;
        if (projectedAttention) {
          for (int group = 0; group < attentionGroups; group++) {
            score += dot(queries[q * ${maxAttentionGroups} + group], keys[k * ${maxAttentionGroups} + group]);
          }
        } else {
          score = mix(
            mix(attentionAt(headRow, queryBin, keyBin), attentionAt(headRow, queryBin, keyBin + 1), ak),
            mix(attentionAt(headRow, queryBin + 1, keyBin), attentionAt(headRow, queryBin + 1, keyBin + 1), ak),
            aq
          );
        }
        score *= scoreScale;
        row[k] = score;
        peak = max(peak, score);
        int pair = head * ${scoresPerHead} + q * ${slots} + k;
        scoreGroups[pair / 4][pair % 4] = score;
      }
      float total = 1.0;
      if (scaledAttention) {
        total = 0.0;
        for (int k = 0; k < ${slots}; k++) {
          row[k] = exp(row[k] - peak);
          total += row[k];
        }
      }
      if (projectedAttention) {
        for (int group = 0; group < attentionGroups; group++) {
          vec4 context = vec4(0.0);
          for (int k = 0; k < ${slots}; k++) {
            context += row[k] * values[k * ${maxAttentionGroups} + group];
          }
          context /= total;
          for (int bin = 0; bin < ${BINS}; bin++) {
            mixed[bin] += dot(weight(group, ${attentionRow + 3 * BINS} + bin), context);
          }
        }
      } else {
        for (int k = 0; k < ${slots}; k++) {
          int key = bins[k];
          float fk = fractions[k];
          float coefficient = valueGain * row[k] / total;
          mixed[key] += coefficient * (1.0 - fk);
          mixed[key + 1] += coefficient * fk;
        }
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

  bool useSoftmax = hiddenActivation == ${ACTIVATION.SOFTMAX};
  vec4 firstHidden[${hiddenGroups}];
  for (int unit = 0; unit < ${hiddenSize}; unit++) {
    float activation = weight(${hiddenBiasColumn}, unit).r;
    for (int group = 0; group < ${features / 4}; group++) {
      activation += dot(weight(group, unit), features[group]);
    }
    if (!inputSkipToSecond) activation = applyInputSkip(activation, unit, bins, fractions, fourierGroups);
    if (attentionHeads > 0) {
      for (int group = 0; group < attentionHeads * ${scoresPerHead / 4}; group++) {
        activation += dot(weight(${scoreColumn} + group, unit), scoreGroups[group]);
      }
    }
    if (useRaySkip) {
      activation += dot(weight(${hiddenRayColumn}, unit), vec4(positionInput, directionInput.x));
      activation += dot(weight(${hiddenRayColumn + 1}, unit).xy, directionInput.yz);
    }
    float hidden = activateHidden(activation);
    if (useSecondHidden || useSoftmax) {
      firstHidden[unit / 4][unit % 4] = hidden;
    } else {
      logits += projectHidden(unit, hidden);
    }
  }
  if (useSecondHidden) {
    if (useSoftmax) softmaxHidden(firstHidden);
    vec4 secondHidden[${hiddenGroups}];
    for (int unit = 0; unit < ${hiddenSize}; unit++) {
      int row = ${secondRow} + unit;
      float activation = weight(${secondBiasColumn}, row).r;
      for (int group = 0; group < ${hiddenGroups}; group++) {
        activation += dot(weight(group, row), firstHidden[group]);
      }
      if (useFourier) {
        for (int group = 0; group < ${features / 4}; group++) {
          activation += dot(weight(${secondSkipColumn} + group, row), fourierGroups[group]);
        }
      }
      if (inputSkipToSecond) activation = applyInputSkip(activation, unit, bins, fractions, fourierGroups);
      if (useSoftmax) {
        secondHidden[unit / 4][unit % 4] = activation;
      } else {
        logits += projectHidden(unit, activateHidden(activation));
      }
    }
    if (useSoftmax) logits += projectSoftmax(secondHidden);
  } else if (useSoftmax) {
    logits += projectSoftmax(firstHidden);
  }
  rgba = 1.0 / (1.0 + exp(-logits));
}
`;
}

export function createShaderPreview(canvas, hiddenSize = DEFAULT_HIDDEN_SIZE, rayEncoding = RAY_ENCODING.SPHERE_ENTRY) {
  const layout = shaderLayout(hiddenSize);
  const {
    textureWidth, textureHeight, outputRow, attentionRow, biasRow, secondRow, secondSkipColumn, secondBiasColumn,
  } = layout;
  const gl = trackWebGLContext(canvas.getContext('webgl2', {
    alpha: true, premultipliedAlpha: false, antialias: false, depth: false, preserveDrawingBuffer: true,
  }), `Neural LOD legacy preview (${canvas.id || 'canvas'})`);
  if (!gl) throw new Error('WebGL 2 is required for the neural preview.');

  function compile(type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    return shader;
  }
  const vertex = compile(gl.VERTEX_SHADER, vertexSource);
  const fragment = compile(gl.FRAGMENT_SHADER, fragmentSource(hiddenSize, layout));
  const program = gl.createProgram();
  gl.attachShader(program, vertex);
  gl.attachShader(program, fragment);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  gl.deleteShader(vertex);
  gl.deleteShader(fragment);
  gl.useProgram(program);
  const vertexArray = gl.createVertexArray();
  gl.bindVertexArray(vertexArray);
  const uniforms = Object.fromEntries(['rayDirection', 'cameraRight', 'cameraUp', 'gridSize', 'rayEncoding',
    'attentionHeads', 'scaledAttention', 'projectedAttention', 'attentionSize', 'useRaySkip', 'hiddenActivation', 'useFourier', 'useSecondHidden', 'inputSkipToSecond'].map(name =>
    [name, gl.getUniformLocation(program, name)]));

  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, textureWidth, textureHeight);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  const packed = new Float32Array(textureWidth * textureHeight * 4);
  const address = (x, y) => (y * textureWidth + x) * 4;

  function bind() {
    gl.useProgram(program);
    gl.bindVertexArray(vertexArray);
    gl.bindTexture(gl.TEXTURE_2D, texture);
  }

  function upload(weights, variant) {
    bind();
    const attention = weights.attention;
    const { count: heads } = attentionShape(variant);
    const attentionSize = variant.projectedAttention ? weights.query.length / BINS
      : attention ? Math.sqrt(attention.length / heads) : 0;
    const scores = heads * scoresPerHead;
    gl.uniform1i(uniforms.attentionHeads, heads);
    gl.uniform1i(uniforms.scaledAttention, Boolean(variant.scaledAttention));
    gl.uniform1i(uniforms.projectedAttention, Boolean(variant.projectedAttention));
    gl.uniform1i(uniforms.attentionSize, attentionSize);
    gl.uniform1i(uniforms.useRaySkip, variant.raySkip);
    gl.uniform1i(uniforms.hiddenActivation, variant.activation);
    gl.uniform1i(uniforms.useFourier, Boolean(variant.fourier));
    gl.uniform1i(uniforms.useSecondHidden, Boolean(variant.secondHidden));
    gl.uniform1i(uniforms.inputSkipToSecond, Boolean(variant.inputSkipToSecond));
    for (let unit = 0; unit < hiddenSize; unit++) {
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
        packed.set(weights.secondDense.subarray(unit * hiddenSize, (unit + 1) * hiddenSize), address(0, row));
        if (weights.secondSkip) {
          packed.set(weights.secondSkip.subarray(unit * features, (unit + 1) * features), address(secondSkipColumn, row));
        }
        packed[address(secondBiasColumn, row)] = weights.secondBias[unit];
      }
    }
    if (attention) {
      for (let bin = 0; bin < heads * attentionSize; bin++) {
        packed.set(attention.subarray(bin * attentionSize, (bin + 1) * attentionSize), address(0, attentionRow + bin));
      }
    }
    if (variant.projectedAttention) {
      // Store projection input rows contiguously for interpolation in the shader.
      for (const [projection, values] of [weights.query, weights.key, weights.value].entries()) {
        for (let bin = 0; bin < BINS; bin++) {
          const start = address(0, attentionRow + projection * BINS + bin);
          for (let channel = 0; channel < attentionSize; channel++) {
            packed[start + channel] = values[channel * BINS + bin];
          }
        }
      }
      for (let bin = 0; bin < BINS; bin++) {
        packed.set(weights.attentionOutput.subarray(bin * attentionSize, (bin + 1) * attentionSize),
          address(0, attentionRow + 3 * BINS + bin));
      }
    }
    packed.set(weights.outputBias, address(0, biasRow));
    for (let channel = 0; channel < 4; channel++) {
      for (let unit = 0; unit < hiddenSize; unit++) {
        const row = outputRow + Math.floor(unit / textureWidth);
        packed[address(unit % textureWidth, row) + channel] = weights.output[channel * hiddenSize + unit];
      }
    }
    const rows = weights.secondDense ? textureHeight : secondRow;
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, textureWidth, rows, gl.RGBA, gl.FLOAT, packed);
  }

  function draw({ direction, right, up }, size) {
    bind();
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

  function dispose() {
    gl.deleteTexture(texture);
    gl.deleteVertexArray(vertexArray);
    gl.deleteProgram(program);
  }

  gl.uniform1f(uniforms.gridSize, canvas.width);
  gl.uniform1i(uniforms.rayEncoding, rayEncoding);
  return { upload, draw, readPixels, dispose };
}
