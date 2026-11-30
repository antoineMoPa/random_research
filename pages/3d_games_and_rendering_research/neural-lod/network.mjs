import { COMPONENTS } from './rays.mjs?v=10';

export const BINS = 12;
const SMALLEST_ATTENTION_SIZE = 8;
export const ATTENTION_SIZES = [SMALLEST_ATTENTION_SIZE, 12, 24, 48];
export const DEFAULT_ATTENTION_SIZE = 24;
export const HIDDEN_SIZES = [128, 256, 512];
export const DEFAULT_HIDDEN_SIZE = 256;
// Six sine/cosine pairs occupy the same skip width as twelve bins.
export const FOURIER_POSITION_BANDS = [1, 2, 4, 8, 16, 32];
export const FOURIER_DIRECTION_BANDS = [0.5, 1, 2, 3, 4, 6];
export const FOURIER_AMPLITUDE = 1 / Math.sqrt(FOURIER_POSITION_BANDS.length);
export const ACTIVATION = { RELU: 0, SIGMOID: 1, SOFTMAX: 2 };
export const ACTIVATION_NAME = {
  [ACTIVATION.RELU]: 'ReLU',
  [ACTIVATION.SIGMOID]: 'Sigmoid',
  [ACTIVATION.SOFTMAX]: 'Softmax',
};
export const DEFAULT_VARIANT = 'sigmoid-parallel';
export const CHAINED_ATTENTION_VARIANT = 'chained-attention';
export const TRANSFORMER_ATTENTION_VARIANT = 'transformer-attention';
export const PARALLEL_ATTENTION_HEADS = 3;
const SLOTS = COMPONENTS.length;
const INPUT_SIZE = SLOTS * BINS;
const SCORE_COUNT = SLOTS * SLOTS;
const CHANNELS = 4;
const attentionGain = 1 / SLOTS;
const layerNormEpsilon = 0.00001;
const layerNormGain = 1 / Math.sqrt(BINS);
export const VARIANTS = {
  'sigmoid-parallel': { name: '3 parallel attention heads · Two sigmoid layers', attention: true, raySkip: false,
    activation: ACTIVATION.SIGMOID, secondHidden: true, inputSkipToSecond: true, attentionHeads: PARALLEL_ATTENTION_HEADS,
    defaultAttentionSize: SMALLEST_ATTENTION_SIZE,
    detail: 'Three independent score maps feed the first sigmoid layer. Their average drives the residual mix.' },
  [TRANSFORMER_ATTENTION_VARIANT]: { name: 'Transformer attention · Q/K/V', attention: true, raySkip: false,
    activation: ACTIVATION.SIGMOID, secondHidden: true, inputSkipToSecond: true, scaledAttention: true,
    projectedAttention: true, defaultAttentionSize: SMALLEST_ATTENTION_SIZE,
    detail: 'Learned query, key, value and output projections mix the ray coordinates before the residual and LayerNorm. The RGBA network keeps its score and encoded-ray skips.' },
  [CHAINED_ATTENTION_VARIANT]: { name: 'Chained attention · One matrix', attention: true, raySkip: false,
    activation: ACTIVATION.SIGMOID, secondHidden: true, inputSkipToSecond: true, scaledAttention: true,
    defaultAttentionSize: SMALLEST_ATTENTION_SIZE,
    detail: 'One matrix produces scaled scores. Softmax across keys supplies the weights for a second multiplication with the original encoded ray values. The scaled scores also feed the first sigmoid layer.' },
  'sigmoid-deep': { name: 'Sigmoid · Two dense layers', attention: true, raySkip: false, activation: ACTIVATION.SIGMOID, secondHidden: true, inputSkipToSecond: true,
    detail: 'Attention scores feed the first sigmoid layer. The encoded ray skips to the second, just before the RGBA head.' },
  'fourier-softmax': { name: 'Fourier · Softmax', attention: true, raySkip: false, activation: ACTIVATION.SOFTMAX, fourier: true,
    detail: 'Applies softmax across the hidden units. The RGBA head uses independent sigmoid outputs.' },
  'fourier-deep-softmax': { name: 'Fourier · Two softmax layers', attention: true, raySkip: false, activation: ACTIVATION.SOFTMAX, fourier: true, secondHidden: true,
    detail: 'Applies softmax separately in both hidden layers and keeps the direct Fourier skip into the second layer.' },
  fourier: { name: 'Fourier features', attention: true, raySkip: false, activation: ACTIVATION.RELU, fourier: true,
    detail: 'Feeds sine and cosine ray features into the hidden layer in place of the binned input skip. Position uses higher frequencies than direction.' },
  'fourier-deep': { name: 'Fourier · Two dense layers', attention: true, raySkip: false, activation: ACTIVATION.RELU, fourier: true, secondHidden: true,
    detail: 'Adds a second ReLU layer before the RGBA head, with a direct skip from the Fourier ray features.' },
  baseline: { name: 'Baseline', attention: true, raySkip: false, activation: ACTIVATION.RELU,
    detail: 'Matrix attention and a ReLU hidden layer.' },
  'ray-skip': { name: 'A · Raw ray skip', attention: true, raySkip: true, activation: ACTIVATION.RELU,
    detail: 'Adds a learned path from the raw ray input into the hidden dense layer.' },
  'no-attention': { name: 'B · No attention', attention: false, raySkip: false, activation: ACTIVATION.RELU,
    detail: 'Feeds the encoded ray directly to LayerNorm and removes the attention-score skip.' },
  sigmoid: { name: 'C · Sigmoid hidden layer', attention: true, raySkip: false, activation: ACTIVATION.SIGMOID,
    detail: 'Replaces the hidden ReLU with sigmoid. The output channels still use sigmoid.' },
};

export function attentionShape(variant, size = variant.defaultAttentionSize ?? DEFAULT_ATTENTION_SIZE) {
  return { count: variant.attentionHeads ?? Number(variant.attention), size };
}

export function weightCount(variant, hiddenSize = DEFAULT_HIDDEN_SIZE,
  attentionSize = variant.defaultAttentionSize ?? DEFAULT_ATTENTION_SIZE) {
  const { raySkip, secondHidden, fourier } = variant;
  const { count, size } = attentionShape(variant, attentionSize);
  return hiddenSize * (2 * INPUT_SIZE + 1) + CHANNELS * (hiddenSize + 1) +
    (variant.projectedAttention ? 4 * BINS * size : count * size ** 2) + count * hiddenSize * SCORE_COUNT + (raySkip ? hiddenSize * SLOTS : 0) +
    (secondHidden ? hiddenSize * (hiddenSize + 1 + (fourier ? INPUT_SIZE : 0)) : 0);
}

export function seededRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function parameter(size, random, fanIn) {
  const value = new Float32Array(size);
  if (fanIn) {
    const range = Math.sqrt(3 / fanIn);
    for (let i = 0; i < size; i++) value[i] = (random() * 2 - 1) * range;
  }
  return { value, gradient: new Float32Array(size), first: new Float32Array(size), second: new Float32Array(size) };
}

function activateHidden(value, activation) {
  switch (activation) {
    case ACTIVATION.SIGMOID: return 1 / (1 + Math.exp(-value));
    case ACTIVATION.SOFTMAX: return value;
    default: return Math.max(value, 0);
  }
}

function softmax(values) {
  let largest = -Infinity;
  for (const value of values) largest = Math.max(largest, value);
  let total = 0;
  for (let unit = 0; unit < values.length; unit++) {
    values[unit] = Math.exp(values[unit] - largest);
    total += values[unit];
  }
  for (let unit = 0; unit < values.length; unit++) values[unit] /= total;
}

function backpropagateActivation(values, gradients, activation) {
  if (activation === ACTIVATION.SOFTMAX) {
    let weightedGradient = 0;
    for (let unit = 0; unit < values.length; unit++) weightedGradient += values[unit] * gradients[unit];
    for (let unit = 0; unit < values.length; unit++) {
      gradients[unit] = values[unit] * (gradients[unit] - weightedGradient);
    }
  } else if (activation === ACTIVATION.SIGMOID) {
    for (let unit = 0; unit < values.length; unit++) gradients[unit] *= values[unit] * (1 - values[unit]);
  } else {
    for (let unit = 0; unit < values.length; unit++) if (values[unit] <= 0) gradients[unit] = 0;
  }
}

function binPosition(value, count) {
  return (Math.max(-1, Math.min(1, value)) + 1) * (count - 1) / 2;
}

function attentionScore(matrix, start, width, query, key, queryFraction, keyFraction) {
  const entry = start + query * width + key;
  return (1 - queryFraction) * ((1 - keyFraction) * matrix[entry] + keyFraction * matrix[entry + 1]) +
    queryFraction * ((1 - keyFraction) * matrix[entry + width] + keyFraction * matrix[entry + width + 1]);
}

export function createNetwork(variant = VARIANTS[DEFAULT_VARIANT], hiddenSize = DEFAULT_HIDDEN_SIZE,
  attentionSize = variant.defaultAttentionSize ?? DEFAULT_ATTENTION_SIZE) {
  const random = seededRandom(731565);
  const dropoutRandom = seededRandom(73091);
  // The source-grounding network uses Xqᵀ W Xk, a residual score mix,
  // per-position LayerNorm and a dense hidden layer. The LOD variants add
  // skips from the encoded ray and attention scores.
  const { count: headCount, size: headSize } = attentionShape(variant, attentionSize);
  const matrixSize = headSize ** 2;
  const scoreCount = headCount * SCORE_COUNT;
  const scaledAttention = Boolean(variant.scaledAttention);
  const scoreScale = scaledAttention ? 1 / Math.sqrt(headSize) : 1;
  const valueGain = scaledAttention ? 1 / headCount : attentionGain / Math.max(1, headCount);
  const attention = headCount && !variant.projectedAttention ? parameter(headCount * matrixSize) : null;
  const hidden = parameter(hiddenSize * INPUT_SIZE, random, SLOTS);
  const hiddenBias = parameter(hiddenSize);
  const output = parameter(CHANNELS * hiddenSize, random, hiddenSize);
  const outputBias = parameter(CHANNELS);
  const rawSkip = parameter(hiddenSize * INPUT_SIZE);
  const scoreSkip = variant.attention ? parameter(hiddenSize * scoreCount, random, scoreCount) : null;
  const hiddenRay = variant.raySkip ? parameter(hiddenSize * SLOTS, random, SLOTS) : null;
  const namedParameters = { hidden, hiddenBias, output, outputBias, rawSkip };
  if (scoreSkip) namedParameters.scoreSkip = scoreSkip;
  if (attention) namedParameters.attention = attention;
  const projections = variant.projectedAttention ? {
    query: parameter(headSize * BINS, random, BINS),
    key: parameter(headSize * BINS, random, BINS),
    value: parameter(headSize * BINS, random, BINS),
    attentionOutput: parameter(BINS * headSize, random, headSize),
  } : null;
  if (projections) Object.assign(namedParameters, projections);
  if (hiddenRay) namedParameters.hiddenRay = hiddenRay;
  const secondHidden = variant.secondHidden ? {
    secondDense: parameter(hiddenSize * hiddenSize, random, hiddenSize / 2),
    secondBias: parameter(hiddenSize),
  } : null;
  if (secondHidden) {
    if (variant.fourier) secondHidden.secondSkip = parameter(hiddenSize * INPUT_SIZE);
    Object.assign(namedParameters, secondHidden);
  }
  const parameters = Object.entries(namedParameters);

  const bins = new Uint8Array(SLOTS);
  const fractions = new Float32Array(SLOTS);
  const attentionBins = new Uint8Array(SLOTS);
  const attentionFractions = new Float32Array(SLOTS);
  const scores = new Float32Array(scoreCount);
  const probabilities = scaledAttention ? new Float32Array(scoreCount) : null;
  const probabilityRows = probabilities && Array.from({ length: headCount * SLOTS },
    (_, row) => probabilities.subarray(row * SLOTS, (row + 1) * SLOTS));
  const valueGradient = new Float32Array(SLOTS);
  const tokenWidth = SLOTS * headSize;
  const queries = projections && new Float32Array(tokenWidth);
  const keys = projections && new Float32Array(tokenWidth);
  const values = projections && new Float32Array(tokenWidth);
  const context = projections && new Float32Array(tokenWidth);
  const queryGradient = projections && new Float32Array(tokenWidth);
  const keyGradient = projections && new Float32Array(tokenWidth);
  const projectedValueGradient = projections && new Float32Array(tokenWidth);
  const contextGradient = projections && new Float32Array(headSize);
  const features = new Float32Array(INPUT_SIZE);
  const inverseStd = new Float32Array(SLOTS);
  const hiddenValues = new Float32Array(hiddenSize);
  const headValues = secondHidden ? new Float32Array(hiddenSize) : hiddenValues;
  const firstMask = new Float32Array(hiddenSize);
  const headMask = secondHidden ? new Float32Array(hiddenSize) : firstMask;
  const firstDropped = new Float32Array(hiddenSize);
  const headDropped = secondHidden ? new Float32Array(hiddenSize) : firstDropped;
  const headGradient = new Float64Array(hiddenSize);
  const hiddenGradient = secondHidden ? new Float64Array(hiddenSize) : headGradient;
  const fourierFeatures = variant.fourier ? new Float32Array(INPUT_SIZE) : null;
  const logits = new Float32Array(CHANNELS);
  const rgba = new Float32Array(CHANNELS);
  const outputGradient = new Float32Array(CHANNELS);
  const featureGradient = new Float32Array(INPUT_SIZE);
  const scoreGradient = new Float32Array(scoreCount);
  let steps = 0;

  function applyInputSkip(value, unit) {
    const start = unit * INPUT_SIZE;
    if (fourierFeatures) {
      for (let i = 0; i < INPUT_SIZE; i++) value += rawSkip.value[start + i] * fourierFeatures[i];
    } else {
      for (let slot = 0; slot < SLOTS; slot++) {
        const index = start + slot * BINS + bins[slot];
        const fraction = fractions[slot];
        value += rawSkip.value[index] * (1 - fraction) + rawSkip.value[index + 1] * fraction;
      }
    }
    return value;
  }

  function accumulateInputSkip(unit, gradient) {
    const start = unit * INPUT_SIZE;
    if (fourierFeatures) {
      for (let i = 0; i < INPUT_SIZE; i++) rawSkip.gradient[start + i] += gradient * fourierFeatures[i];
    } else {
      for (let slot = 0; slot < SLOTS; slot++) {
        const entry = start + slot * BINS + bins[slot];
        rawSkip.gradient[entry] += gradient * (1 - fractions[slot]);
        rawSkip.gradient[entry + 1] += gradient * fractions[slot];
      }
    }
  }

  function applyDropout(values, mask, dropped, keepProbability) {
    const scale = 1 / keepProbability;
    for (let unit = 0; unit < hiddenSize; unit++) {
      mask[unit] = dropoutRandom() < keepProbability ? scale : 0;
      dropped[unit] = values[unit] * mask[unit];
    }
    return dropped;
  }

  function projectTokens(weights, output) {
    for (let slot = 0; slot < SLOTS; slot++) {
      const fraction = fractions[slot];
      for (let channel = 0; channel < headSize; channel++) {
        const index = channel * BINS + bins[slot];
        output[slot * headSize + channel] = weights[index] * (1 - fraction) + weights[index + 1] * fraction;
      }
    }
  }

  function mixProjectedValues(query) {
    const row = query * SLOTS;
    const weights = probabilityRows[query];
    const start = query * headSize;
    for (let key = 0; key < SLOTS; key++) {
      let dot = 0;
      for (let channel = 0; channel < headSize; channel++) {
        dot += queries[start + channel] * keys[key * headSize + channel];
      }
      scores[row + key] = weights[key] = scoreScale * dot;
    }
    softmax(weights);
    for (let channel = 0; channel < headSize; channel++) {
      let mixed = 0;
      for (let key = 0; key < SLOTS; key++) mixed += weights[key] * values[key * headSize + channel];
      context[start + channel] = mixed;
    }
    for (let bin = 0; bin < BINS; bin++) {
      let mixed = 0;
      for (let channel = 0; channel < headSize; channel++) {
        mixed += projections.attentionOutput.value[bin * headSize + channel] * context[start + channel];
      }
      features[query * BINS + bin] += mixed;
    }
  }

  function accumulateTokenProjection(parameter, gradient) {
    for (let slot = 0; slot < SLOTS; slot++) {
      const fraction = fractions[slot];
      for (let channel = 0; channel < headSize; channel++) {
        const index = channel * BINS + bins[slot];
        const sample = gradient[slot * headSize + channel];
        parameter.gradient[index] += sample * (1 - fraction);
        parameter.gradient[index + 1] += sample * fraction;
      }
    }
  }

  function accumulateProjectedAttention() {
    queryGradient.fill(0);
    keyGradient.fill(0);
    projectedValueGradient.fill(0);
    const output = projections.attentionOutput;
    for (let q = 0; q < SLOTS; q++) {
      const start = q * headSize;
      const weights = probabilityRows[q];
      contextGradient.fill(0);
      for (let bin = 0; bin < BINS; bin++) {
        const gradient = featureGradient[q * BINS + bin];
        for (let channel = 0; channel < headSize; channel++) {
          const index = bin * headSize + channel;
          output.gradient[index] += gradient * context[start + channel];
          contextGradient[channel] += gradient * output.value[index];
        }
      }
      let expectedGradient = 0;
      for (let k = 0; k < SLOTS; k++) {
        let gradient = 0;
        for (let channel = 0; channel < headSize; channel++) {
          const index = k * headSize + channel;
          projectedValueGradient[index] += weights[k] * contextGradient[channel];
          gradient += values[index] * contextGradient[channel];
        }
        valueGradient[k] = gradient;
        expectedGradient += weights[k] * gradient;
      }
      for (let k = 0; k < SLOTS; k++) {
        const gradient = scoreScale *
          (scoreGradient[q * SLOTS + k] + weights[k] * (valueGradient[k] - expectedGradient));
        for (let channel = 0; channel < headSize; channel++) {
          const index = k * headSize + channel;
          queryGradient[start + channel] += gradient * keys[index];
          keyGradient[index] += gradient * queries[start + channel];
        }
      }
    }
    accumulateTokenProjection(projections.query, queryGradient);
    accumulateTokenProjection(projections.key, keyGradient);
    accumulateTokenProjection(projections.value, projectedValueGradient);
  }

  function forward(rays, offset, keepProbability) {
    for (let slot = 0; slot < SLOTS; slot++) {
      // Continuous coordinates interpolate the two neighboring rows of the
      // original page's one-hot input image.
      const value = rays[offset + slot];
      const coordinate = binPosition(value, BINS);
      bins[slot] = Math.min(Math.floor(coordinate), BINS - 2);
      fractions[slot] = coordinate - bins[slot];
      if (attention) {
        const position = binPosition(value, headSize);
        attentionBins[slot] = Math.min(Math.floor(position), headSize - 2);
        attentionFractions[slot] = position - attentionBins[slot];
      }
      if (fourierFeatures) {
        const bands = slot < 3 ? FOURIER_POSITION_BANDS : FOURIER_DIRECTION_BANDS;
        const angle = Math.PI * value;
        for (let band = 0; band < bands.length; band++) {
          const feature = slot * BINS + band * 2;
          const phase = angle * bands[band];
          fourierFeatures[feature] = FOURIER_AMPLITUDE * Math.sin(phase);
          fourierFeatures[feature + 1] = FOURIER_AMPLITUDE * Math.cos(phase);
        }
      }
    }
    features.fill(0);
    if (projections) {
      projectTokens(projections.query.value, queries);
      projectTokens(projections.key.value, keys);
      projectTokens(projections.value.value, values);
    }
    const matrix = attention?.value;
    for (let q = 0; q < SLOTS; q++) {
      const start = q * BINS;
      const fq = fractions[q];
      features[start + bins[q]] = 1 - fq;
      features[start + bins[q] + 1] = fq;
      if (projections) mixProjectedValues(q);
      for (let head = 0; matrix && head < headCount; head++) {
        const row = head * SCORE_COUNT + q * SLOTS;
        for (let k = 0; k < SLOTS; k++) {
          scores[row + k] = scoreScale * attentionScore(matrix, head * matrixSize, headSize,
            attentionBins[q], attentionBins[k], attentionFractions[q], attentionFractions[k]);
        }
        const weights = probabilityRows?.[head * SLOTS + q];
        if (weights) {
          for (let k = 0; k < SLOTS; k++) weights[k] = scores[row + k];
          softmax(weights);
        }
        for (let k = 0; k < SLOTS; k++) {
          const key = bins[k];
          const fk = fractions[k];
          const coefficient = valueGain * (weights ? weights[k] : scores[row + k]);
          features[start + key] += coefficient * (1 - fk);
          features[start + key + 1] += coefficient * fk;
        }
      }
      let sum = 0, squares = 0;
      for (let bin = 0; bin < BINS; bin++) {
        const value = features[start + bin];
        sum += value;
        squares += value * value;
      }
      const mean = sum / BINS;
      inverseStd[q] = 1 / Math.sqrt(Math.max(squares / BINS - mean * mean, 0) + layerNormEpsilon);
      for (let bin = 0; bin < BINS; bin++) {
        features[start + bin] = (features[start + bin] - mean) * inverseStd[q] * layerNormGain;
      }
    }
    for (let unit = 0; unit < hiddenSize; unit++) {
      let value = hiddenBias.value[unit];
      const start = unit * INPUT_SIZE;
      for (let i = 0; i < INPUT_SIZE; i++) value += hidden.value[start + i] * features[i];
      if (!variant.inputSkipToSecond) value = applyInputSkip(value, unit);
      if (scoreSkip) {
        for (let pair = 0; pair < scoreCount; pair++) value += scoreSkip.value[unit * scoreCount + pair] * scores[pair];
      }
      if (hiddenRay) {
        for (let slot = 0; slot < SLOTS; slot++) value += hiddenRay.value[unit * SLOTS + slot] * rays[offset + slot];
      }
      hiddenValues[unit] = activateHidden(value, variant.activation);
    }
    if (variant.activation === ACTIVATION.SOFTMAX) softmax(hiddenValues);
    const firstOutput = keepProbability < 1 ? applyDropout(hiddenValues, firstMask, firstDropped, keepProbability) : hiddenValues;
    let finalOutput = firstOutput;
    if (secondHidden) {
      const { secondDense, secondBias, secondSkip } = secondHidden;
      for (let unit = 0; unit < hiddenSize; unit++) {
        let value = secondBias.value[unit];
        const denseStart = unit * hiddenSize;
        for (let i = 0; i < hiddenSize; i++) value += secondDense.value[denseStart + i] * firstOutput[i];
        if (secondSkip) {
          const skipStart = unit * INPUT_SIZE;
          for (let i = 0; i < INPUT_SIZE; i++) value += secondSkip.value[skipStart + i] * fourierFeatures[i];
        }
        if (variant.inputSkipToSecond) value = applyInputSkip(value, unit);
        headValues[unit] = activateHidden(value, variant.activation);
      }
      if (variant.activation === ACTIVATION.SOFTMAX) softmax(headValues);
      finalOutput = keepProbability < 1 ? applyDropout(headValues, headMask, headDropped, keepProbability) : headValues;
    }
    for (let channel = 0; channel < CHANNELS; channel++) {
      let logit = outputBias.value[channel];
      for (let unit = 0; unit < hiddenSize; unit++) logit += output.value[channel * hiddenSize + unit] * finalOutput[unit];
      logits[channel] = logit;
      rgba[channel] = 1 / (1 + Math.exp(-logit));
    }
  }

  function predict(rays, offset) {
    forward(rays, offset, 1);
    return rgba;
  }

  function accumulate(ray, pixels, index, dropoutRate = 0) {
    forward(ray, 0, 1 - dropoutRate);
    const finalOutput = dropoutRate ? headDropped : headValues;
    const pixel = index * CHANNELS;
    const alpha = pixels[pixel + 3] / 255;
    let loss = 0;
    for (let channel = 0; channel < CHANNELS; channel++) {
      const target = pixels[pixel + channel] / 255;
      const error = rgba[channel] - target;
      // Independent sigmoid outputs. The RGB channels learn where the mesh
      // covers the ray. Every ray through the sphere supervises alpha.
      const gradient = channel === 3 ? error : alpha * error * rgba[channel] * (1 - rgba[channel]);
      loss += channel === 3 ? -(alpha * Math.log(Math.max(rgba[3], 1e-7)) +
        (1 - alpha) * Math.log(Math.max(1 - rgba[3], 1e-7))) : 0.5 * alpha * error * error;
      outputGradient[channel] = gradient;
      outputBias.gradient[channel] += gradient;
      for (let unit = 0; unit < hiddenSize; unit++) output.gradient[channel * hiddenSize + unit] += gradient * finalOutput[unit];
    }

    for (let unit = 0; unit < hiddenSize; unit++) {
      let gradient = 0;
      for (let channel = 0; channel < CHANNELS; channel++) gradient += outputGradient[channel] * output.value[channel * hiddenSize + unit];
      headGradient[unit] = dropoutRate ? gradient * headMask[unit] : gradient;
    }
    backpropagateActivation(headValues, headGradient, variant.activation);
    if (secondHidden) {
      const { secondDense, secondBias, secondSkip } = secondHidden;
      hiddenGradient.fill(0);
      const firstOutput = dropoutRate ? firstDropped : hiddenValues;
      for (let unit = 0; unit < hiddenSize; unit++) {
        const gradient = headGradient[unit];
        if (gradient === 0) continue;
        const denseStart = unit * hiddenSize;
        secondBias.gradient[unit] += gradient;
        for (let i = 0; i < hiddenSize; i++) {
          secondDense.gradient[denseStart + i] += gradient * firstOutput[i];
          hiddenGradient[i] += gradient * secondDense.value[denseStart + i];
        }
        if (secondSkip) {
          const skipStart = unit * INPUT_SIZE;
          for (let i = 0; i < INPUT_SIZE; i++) secondSkip.gradient[skipStart + i] += gradient * fourierFeatures[i];
        }
        if (variant.inputSkipToSecond) accumulateInputSkip(unit, gradient);
      }
      if (dropoutRate) {
        for (let unit = 0; unit < hiddenSize; unit++) hiddenGradient[unit] *= firstMask[unit];
      }
      backpropagateActivation(hiddenValues, hiddenGradient, variant.activation);
    }

    featureGradient.fill(0);
    scoreGradient.fill(0);
    for (let unit = 0; unit < hiddenSize; unit++) {
      const gradient = hiddenGradient[unit];
      if (gradient === 0) continue;
      hiddenBias.gradient[unit] += gradient;
      const start = unit * INPUT_SIZE;
      for (let i = 0; i < INPUT_SIZE; i++) {
        hidden.gradient[start + i] += gradient * features[i];
        if (scoreSkip) featureGradient[i] += gradient * hidden.value[start + i];
      }
      if (!variant.inputSkipToSecond) accumulateInputSkip(unit, gradient);
      if (scoreSkip) {
        for (let pair = 0; pair < scoreCount; pair++) {
          const entry = unit * scoreCount + pair;
          scoreSkip.gradient[entry] += gradient * scores[pair];
          scoreGradient[pair] += gradient * scoreSkip.value[entry];
        }
      }
      if (hiddenRay) {
        for (let slot = 0; slot < SLOTS; slot++) hiddenRay.gradient[unit * SLOTS + slot] += gradient * ray[slot];
      }
    }

    if (!scoreSkip) return loss;
    for (let q = 0; q < SLOTS; q++) {
      const start = q * BINS;
      let meanGradient = 0, meanProduct = 0;
      for (let bin = 0; bin < BINS; bin++) {
        meanGradient += featureGradient[start + bin];
        meanProduct += featureGradient[start + bin] * features[start + bin] / layerNormGain;
      }
      meanGradient /= BINS;
      meanProduct /= BINS;
      const scale = layerNormGain * inverseStd[q];
      for (let bin = 0; bin < BINS; bin++) {
        featureGradient[start + bin] = scale *
          (featureGradient[start + bin] - meanGradient - features[start + bin] / layerNormGain * meanProduct);
      }
      if (projections) continue;
      for (let k = 0; k < SLOTS; k++) {
        const key = bins[k];
        const fraction = fractions[k];
        valueGradient[k] = valueGain *
          (featureGradient[start + key] * (1 - fraction) + featureGradient[start + key + 1] * fraction);
      }
      const fq = attentionFractions[q];
      for (let head = 0; head < headCount; head++) {
        const row = head * SCORE_COUNT + q * SLOTS;
        const weights = probabilityRows?.[head * SLOTS + q];
        let weightedGradient = 0;
        if (weights) {
          for (let k = 0; k < SLOTS; k++) weightedGradient += weights[k] * valueGradient[k];
        }
        for (let k = 0; k < SLOTS; k++) {
          const mixGradient = weights ? weights[k] * (valueGradient[k] - weightedGradient) : valueGradient[k];
          const gradient = scoreScale * (scoreGradient[row + k] + mixGradient);
          const fk = attentionFractions[k];
          const entry = head * matrixSize + attentionBins[q] * headSize + attentionBins[k];
          attention.gradient[entry] += gradient * (1 - fq) * (1 - fk);
          attention.gradient[entry + 1] += gradient * (1 - fq) * fk;
          attention.gradient[entry + headSize] += gradient * fq * (1 - fk);
          attention.gradient[entry + headSize + 1] += gradient * fq * fk;
        }
      }
    }
    if (projections) accumulateProjectedAttention();
    return loss;
  }

  function update(batchSize, learningRate) {
    steps++;
    const firstCorrection = 1 - 0.9 ** steps;
    const secondCorrection = 1 - 0.999 ** steps;
    for (const [, { value, gradient, first, second }] of parameters) {
      for (let i = 0; i < value.length; i++) {
        const sample = gradient[i] / batchSize;
        first[i] = 0.9 * first[i] + 0.1 * sample;
        second[i] = 0.999 * second[i] + 0.001 * sample * sample;
        value[i] -= learningRate * (first[i] / firstCorrection) / (Math.sqrt(second[i] / secondCorrection) + 1e-8);
      }
      gradient.fill(0);
    }
  }

  function snapshot() {
    return Object.fromEntries(parameters.map(([name, { value }]) => [name, value.slice()]));
  }

  function loadWeights(weights) {
    for (const [name, { value }] of parameters) value.set(weights[name]);
  }

  function inspectActivations(ray) {
    predict(ray, 0);
    return { features, fourierFeatures, hiddenValues, secondValues: secondHidden ? headValues : null, logits, rgba };
  }

  return { predict, accumulate, update, snapshot, loadWeights, inspectActivations, get steps() { return steps; } };
}
