import { COMPONENTS } from './rays.mjs';

export const BINS = 12;
export const HIDDEN_SIZE = 128;
// Six sine/cosine pairs occupy the same skip width as twelve bins.
export const FOURIER_POSITION_BANDS = [1, 2, 4, 8, 16, 32];
export const FOURIER_DIRECTION_BANDS = [0.5, 1, 2, 3, 4, 6];
export const FOURIER_AMPLITUDE = 1 / Math.sqrt(FOURIER_POSITION_BANDS.length);
export const DEFAULT_VARIANT = 'fourier';
const SLOTS = COMPONENTS.length;
const INPUT_SIZE = SLOTS * BINS;
const SCORE_COUNT = SLOTS * SLOTS;
const CHANNELS = 4;
const attentionGain = 1 / SLOTS;
const layerNormEpsilon = 0.00001;
const layerNormGain = 1 / Math.sqrt(BINS);
export const VARIANTS = {
  fourier: { name: 'Fourier features', attention: true, raySkip: false, sigmoid: false, fourier: true,
    detail: 'Feeds sine and cosine ray features into Dense 128 in place of the binned input skip. Position uses higher frequencies than direction.' },
  'fourier-deep': { name: 'Fourier · Two dense layers', attention: true, raySkip: false, sigmoid: false, fourier: true, secondHidden: true,
    detail: 'Adds a second 128-unit ReLU layer before the RGBA head, with a direct skip from the Fourier ray features.' },
  baseline: { name: 'Baseline', attention: true, raySkip: false, sigmoid: false,
    detail: 'Matrix attention and a ReLU hidden layer.' },
  'ray-skip': { name: 'A · Sphere-ray skip', attention: true, raySkip: true, sigmoid: false,
    detail: 'Adds a learned path from all six raw ray values into the hidden dense layer.' },
  'no-attention': { name: 'B · No attention', attention: false, raySkip: false, sigmoid: false,
    detail: 'Feeds the encoded ray directly to LayerNorm and removes the attention-score skip.' },
  sigmoid: { name: 'C · Sigmoid hidden layer', attention: true, raySkip: false, sigmoid: true,
    detail: 'Replaces the hidden ReLU with sigmoid. The output channels still use sigmoid.' },
};

export function weightCount({ attention, raySkip, secondHidden }) {
  return HIDDEN_SIZE * (2 * INPUT_SIZE + 1) + CHANNELS * (HIDDEN_SIZE + 1) +
    (attention ? BINS * BINS + HIDDEN_SIZE * SCORE_COUNT : 0) + (raySkip ? HIDDEN_SIZE * SLOTS : 0) +
    (secondHidden ? HIDDEN_SIZE * (HIDDEN_SIZE + INPUT_SIZE + 1) : 0);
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

export function createNetwork(variant = VARIANTS[DEFAULT_VARIANT]) {
  const random = seededRandom(731565);
  // The source-grounding network uses Xqᵀ W Xk, a residual score mix,
  // per-position LayerNorm and one 128-unit ReLU layer. The experiment feeds
  // the encoded input and score skips into that hidden layer.
  const attention = variant.attention ? parameter(BINS * BINS) : null;
  const hidden = parameter(HIDDEN_SIZE * INPUT_SIZE, random, SLOTS);
  const hiddenBias = parameter(HIDDEN_SIZE);
  const output = parameter(CHANNELS * HIDDEN_SIZE, random, HIDDEN_SIZE);
  const outputBias = parameter(CHANNELS);
  const rawSkip = parameter(HIDDEN_SIZE * INPUT_SIZE);
  const scoreSkip = variant.attention ? parameter(HIDDEN_SIZE * SCORE_COUNT, random, SCORE_COUNT) : null;
  const hiddenRay = variant.raySkip ? parameter(HIDDEN_SIZE * SLOTS, random, SLOTS) : null;
  const namedParameters = { hidden, hiddenBias, output, outputBias, rawSkip };
  if (attention) Object.assign(namedParameters, { attention, scoreSkip });
  if (hiddenRay) namedParameters.hiddenRay = hiddenRay;
  const secondHidden = variant.secondHidden ? {
    secondDense: parameter(HIDDEN_SIZE * HIDDEN_SIZE, random, HIDDEN_SIZE / 2),
    secondBias: parameter(HIDDEN_SIZE),
    secondSkip: parameter(HIDDEN_SIZE * INPUT_SIZE),
  } : null;
  if (secondHidden) Object.assign(namedParameters, secondHidden);
  const parameters = Object.entries(namedParameters);

  const bins = new Uint8Array(SLOTS);
  const fractions = new Float32Array(SLOTS);
  const scores = new Float32Array(SCORE_COUNT);
  const features = new Float32Array(INPUT_SIZE);
  const inverseStd = new Float32Array(SLOTS);
  const hiddenValues = new Float32Array(HIDDEN_SIZE);
  const headValues = secondHidden ? new Float32Array(HIDDEN_SIZE) : hiddenValues;
  const headGradient = new Float64Array(HIDDEN_SIZE);
  const hiddenGradient = secondHidden ? new Float64Array(HIDDEN_SIZE) : headGradient;
  const fourierFeatures = variant.fourier ? new Float32Array(INPUT_SIZE) : null;
  const rgba = new Float32Array(CHANNELS);
  const outputGradient = new Float32Array(CHANNELS);
  const featureGradient = new Float32Array(INPUT_SIZE);
  const scoreGradient = new Float32Array(SCORE_COUNT);
  let steps = 0;

  function predict(rays, offset) {
    for (let slot = 0; slot < SLOTS; slot++) {
      // Continuous coordinates interpolate the two neighboring rows of the
      // original page's one-hot input image.
      const coordinate = (Math.max(-1, Math.min(1, rays[offset + slot])) + 1) * (BINS - 1) / 2;
      bins[slot] = Math.min(Math.floor(coordinate), BINS - 2);
      fractions[slot] = coordinate - bins[slot];
      if (fourierFeatures) {
        const bands = slot < 3 ? FOURIER_POSITION_BANDS : FOURIER_DIRECTION_BANDS;
        const angle = Math.PI * rays[offset + slot];
        for (let band = 0; band < bands.length; band++) {
          const feature = slot * BINS + band * 2;
          const phase = angle * bands[band];
          fourierFeatures[feature] = FOURIER_AMPLITUDE * Math.sin(phase);
          fourierFeatures[feature + 1] = FOURIER_AMPLITUDE * Math.cos(phase);
        }
      }
    }
    features.fill(0);
    const matrix = attention?.value;
    for (let q = 0; q < SLOTS; q++) {
      const start = q * BINS;
      const query = bins[q] * BINS;
      const fq = fractions[q];
      features[start + bins[q]] = 1 - fq;
      features[start + bins[q] + 1] = fq;
      if (matrix) {
        for (let k = 0; k < SLOTS; k++) {
          const key = bins[k];
          const fk = fractions[k];
          const pair = query + key;
          const score = (1 - fq) * ((1 - fk) * matrix[pair] + fk * matrix[pair + 1]) +
            fq * ((1 - fk) * matrix[pair + BINS] + fk * matrix[pair + BINS + 1]);
          scores[q * SLOTS + k] = score;
          features[start + key] += attentionGain * score * (1 - fk);
          features[start + key + 1] += attentionGain * score * fk;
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
    for (let unit = 0; unit < HIDDEN_SIZE; unit++) {
      let value = hiddenBias.value[unit];
      const start = unit * INPUT_SIZE;
      for (let i = 0; i < INPUT_SIZE; i++) value += hidden.value[start + i] * features[i];
      if (fourierFeatures) {
        for (let i = 0; i < INPUT_SIZE; i++) value += rawSkip.value[start + i] * fourierFeatures[i];
      } else {
        for (let slot = 0; slot < SLOTS; slot++) {
          const index = start + slot * BINS + bins[slot];
          const fraction = fractions[slot];
          value += rawSkip.value[index] * (1 - fraction) + rawSkip.value[index + 1] * fraction;
        }
      }
      if (scoreSkip) {
        for (let pair = 0; pair < SCORE_COUNT; pair++) value += scoreSkip.value[unit * SCORE_COUNT + pair] * scores[pair];
      }
      if (hiddenRay) {
        for (let slot = 0; slot < SLOTS; slot++) value += hiddenRay.value[unit * SLOTS + slot] * rays[offset + slot];
      }
      hiddenValues[unit] = variant.sigmoid ? 1 / (1 + Math.exp(-value)) : Math.max(value, 0);
    }
    if (secondHidden) {
      const { secondDense, secondBias, secondSkip } = secondHidden;
      for (let unit = 0; unit < HIDDEN_SIZE; unit++) {
        let value = secondBias.value[unit];
        const denseStart = unit * HIDDEN_SIZE;
        const skipStart = unit * INPUT_SIZE;
        for (let i = 0; i < HIDDEN_SIZE; i++) value += secondDense.value[denseStart + i] * hiddenValues[i];
        for (let i = 0; i < INPUT_SIZE; i++) value += secondSkip.value[skipStart + i] * fourierFeatures[i];
        headValues[unit] = Math.max(value, 0);
      }
    }
    for (let channel = 0; channel < CHANNELS; channel++) {
      let logit = outputBias.value[channel];
      for (let unit = 0; unit < HIDDEN_SIZE; unit++) logit += output.value[channel * HIDDEN_SIZE + unit] * headValues[unit];
      rgba[channel] = 1 / (1 + Math.exp(-logit));
    }
    return rgba;
  }

  function accumulate(ray, pixels, index) {
    predict(ray, 0);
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
      for (let unit = 0; unit < HIDDEN_SIZE; unit++) output.gradient[channel * HIDDEN_SIZE + unit] += gradient * headValues[unit];
    }

    for (let unit = 0; unit < HIDDEN_SIZE; unit++) {
      let gradient = 0;
      for (let channel = 0; channel < CHANNELS; channel++) gradient += outputGradient[channel] * output.value[channel * HIDDEN_SIZE + unit];
      headGradient[unit] = gradient;
    }
    if (secondHidden) {
      const { secondDense, secondBias, secondSkip } = secondHidden;
      hiddenGradient.fill(0);
      for (let unit = 0; unit < HIDDEN_SIZE; unit++) {
        if (headValues[unit] <= 0) continue;
        const gradient = headGradient[unit];
        const denseStart = unit * HIDDEN_SIZE;
        const skipStart = unit * INPUT_SIZE;
        secondBias.gradient[unit] += gradient;
        for (let i = 0; i < HIDDEN_SIZE; i++) {
          secondDense.gradient[denseStart + i] += gradient * hiddenValues[i];
          hiddenGradient[i] += gradient * secondDense.value[denseStart + i];
        }
        for (let i = 0; i < INPUT_SIZE; i++) secondSkip.gradient[skipStart + i] += gradient * fourierFeatures[i];
      }
    }

    featureGradient.fill(0);
    scoreGradient.fill(0);
    for (let unit = 0; unit < HIDDEN_SIZE; unit++) {
      if (hiddenValues[unit] <= 0) continue;
      let gradient = hiddenGradient[unit];
      if (variant.sigmoid) gradient *= hiddenValues[unit] * (1 - hiddenValues[unit]);
      hiddenBias.gradient[unit] += gradient;
      const start = unit * INPUT_SIZE;
      for (let i = 0; i < INPUT_SIZE; i++) {
        hidden.gradient[start + i] += gradient * features[i];
        if (attention) featureGradient[i] += gradient * hidden.value[start + i];
      }
      if (fourierFeatures) {
        for (let i = 0; i < INPUT_SIZE; i++) rawSkip.gradient[start + i] += gradient * fourierFeatures[i];
      } else {
        for (let slot = 0; slot < SLOTS; slot++) {
          const entry = start + slot * BINS + bins[slot];
          rawSkip.gradient[entry] += gradient * (1 - fractions[slot]);
          rawSkip.gradient[entry + 1] += gradient * fractions[slot];
        }
      }
      if (scoreSkip) {
        for (let pair = 0; pair < SCORE_COUNT; pair++) {
          const entry = unit * SCORE_COUNT + pair;
          scoreSkip.gradient[entry] += gradient * scores[pair];
          scoreGradient[pair] += gradient * scoreSkip.value[entry];
        }
      }
      if (hiddenRay) {
        for (let slot = 0; slot < SLOTS; slot++) hiddenRay.gradient[unit * SLOTS + slot] += gradient * ray[slot];
      }
    }

    if (!attention) return loss;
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
      const fq = fractions[q];
      for (let k = 0; k < SLOTS; k++) {
        const key = bins[k];
        const fk = fractions[k];
        const pair = q * SLOTS + k;
        const gradient = scoreGradient[pair] +
          attentionGain * (featureGradient[start + key] * (1 - fk) + featureGradient[start + key + 1] * fk);
        const entry = bins[q] * BINS + key;
        attention.gradient[entry] += gradient * (1 - fq) * (1 - fk);
        attention.gradient[entry + 1] += gradient * (1 - fq) * fk;
        attention.gradient[entry + BINS] += gradient * fq * (1 - fk);
        attention.gradient[entry + BINS + 1] += gradient * fq * fk;
      }
    }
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

  return { predict, accumulate, update, snapshot, get steps() { return steps; } };
}
