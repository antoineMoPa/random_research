// Stride-one/stride-two convolutions and bilinear upsampling from 000125.py.
import { dense, normalize, decodePlanes } from './latent-field.js';
import { project } from './denoiser.js';

const SIDE = 64;
const BACKGROUND = [.068, .073, .101];

function coordinates(input, channels, rank, subtractBackground = false) {
  const points = SIDE ** rank;
  const output = new Float32Array(points * (channels + rank));
  for (let point = 0; point < points; point++) {
    for (let channel = 0; channel < channels; channel++) {
      const value = input[point * channels + channel];
      output[channel * points + point] = subtractBackground ? value - BACKGROUND[channel] : value;
    }
    for (let axis = 0; axis < rank; axis++) {
      const index = Math.floor(point / SIDE ** (rank - axis - 1)) % SIDE;
      output[(channels + axis) * points + point] = 2 * index / (SIDE - 1) - 1;
    }
  }
  return output;
}

function convolution(input, side, rank, stride, tensors, prefix, relu = true) {
  const weight = tensors[prefix + '.weight'];
  const bias = tensors[prefix + '.bias'];
  const inputPoints = side ** rank;
  const inputChannels = input.length / inputPoints;
  const paddedSide = side + 2, paddedPoints = paddedSide ** rank;
  const outputSide = Math.ceil(side / stride), outputPoints = outputSide ** rank;
  const padded = new Float32Array(inputChannels * paddedPoints);

  // Pad each input channel with one zero cell on every side.
  for (let channel = 0; channel < inputChannels; channel++) {
    for (let row = 0; row < side ** (rank - 1); row++) {
      let destination = channel * paddedPoints + 1;
      for (let axis = 0; axis < rank - 1; axis++) {
        const coordinate = Math.floor(row / side ** (rank - 2 - axis)) % side;
        destination += (coordinate + 1) * paddedSide ** (rank - axis - 1);
      }
      const source = channel * inputPoints + row * side;
      padded.set(input.subarray(source, source + side), destination);
    }
  }

  const kernelSize = 3 ** rank;
  const kernelOffsets = new Int32Array(kernelSize);
  for (let i = 0; i < kernelSize; i++) {
    for (let axis = 0; axis < rank; axis++) {
      kernelOffsets[i] += (Math.floor(i / 3 ** (rank - axis - 1)) % 3) * paddedSide ** (rank - axis - 1);
    }
  }
  const starts = new Int32Array(outputPoints);
  for (let point = 0; point < outputPoints; point++) {
    for (let axis = 0; axis < rank; axis++) {
      const coordinate = Math.floor(point / outputSide ** (rank - axis - 1)) % outputSide;
      starts[point] += stride * coordinate * paddedSide ** (rank - axis - 1);
    }
  }

  const output = new Float32Array(bias.length * outputPoints);
  for (let channel = 0; channel < bias.length; channel++) {
    for (let point = 0; point < outputPoints; point++) {
      let total = bias[channel];
      for (let source = 0; source < inputChannels; source++) {
        const inputBase = source * paddedPoints + starts[point];
        const weightBase = (channel * inputChannels + source) * kernelSize;
        for (let k = 0; k < kernelSize; k++) {
          total += padded[inputBase + kernelOffsets[k]] * weight[weightBase + k];
        }
      }
      output[channel * outputPoints + point] = relu ? Math.max(0, total) : total;
    }
  }
  return output;
}

function upsample(input, side) {
  const outputSide = 2 * side;
  const inputPoints = side ** 2, outputPoints = outputSide ** 2;
  const channels = input.length / inputPoints;
  const output = new Float32Array(channels * outputPoints);
  const source = Float64Array.from({length: outputSide}, (_, i) => Math.min(side - 1, Math.max(0, (i + .5) / 2 - .5)));
  for (let channel = 0; channel < channels; channel++) {
    const inputBase = channel * inputPoints, outputBase = channel * outputPoints;
    for (let y = 0; y < outputSide; y++) {
      const y0 = Math.floor(source[y]), y1 = Math.min(side - 1, y0 + 1), dy = source[y] - y0;
      for (let x = 0; x < outputSide; x++) {
        const x0 = Math.floor(source[x]), x1 = Math.min(side - 1, x0 + 1), dx = source[x] - x0;
        const a = input[inputBase + y0 * side + x0] * (1 - dx) + input[inputBase + y0 * side + x1] * dx;
        const b = input[inputBase + y1 * side + x0] * (1 - dx) + input[inputBase + y1 * side + x1] * dx;
        output[outputBase + y * outputSide + x] = a * (1 - dy) + b * dy;
      }
    }
  }
  return output;
}

function channelProjection(features, tensors, prefix, relu = false) {
  const bias = tensors[prefix + '.bias'], weights = tensors[prefix + '.weight'];
  const inputSize = weights.length / bias.length;
  const groups = features.length / inputSize;
  if (groups === 1) return dense(features, tensors, prefix, relu);
  if (!Number.isInteger(groups) || bias.length % groups !== 0) throw Error('Invalid channel groups');
  const outputSize = bias.length / groups;
  const code = new Float32Array(bias.length);
  for (let group = 0; group < groups; group++) {
    project(features.subarray(group * inputSize, (group + 1) * inputSize),
      weights.subarray(group * inputSize * outputSize, (group + 1) * inputSize * outputSize),
      bias.subarray(group * outputSize, (group + 1) * outputSize),
      code.subarray(group * outputSize, (group + 1) * outputSize), relu);
  }
  return code;
}

export function imageCode(image, tensors) {
  let features = coordinates(image, 3, 2, true);
  features = convolution(features, 64, 2, 1, tensors, 'image_encoder.0.1');
  features = convolution(features, 64, 2, 2, tensors, 'image_encoder.0.3');
  features = convolution(features, 32, 2, 2, tensors, 'image_encoder.0.5');
  if (tensors['image_encoder.0.7.weight']) {
    features = convolution(features, 16, 2, 1, tensors, 'image_encoder.0.7');
  }
  const code = normalize(channelProjection(features, tensors, 'image_encoder.1'), tensors, 'image_encoder.2');
  if (tensors['image_encoder.3.down.weight']) {
    const hidden = dense(code, tensors, 'image_encoder.3.down', true);
    const correction = dense(hidden, tensors, 'image_encoder.3.up');
    for (let i = 0; i < code.length; i++) code[i] += correction[i];
  }
  return code;
}

export function fieldCode(field, tensors) {
  let features = coordinates(field, 4, 3);
  features = convolution(features, 64, 3, 1, tensors, 'field_stem.1');
  features = convolution(features, 64, 3, 2, tensors, 'field_stem.3');
  features = convolution(features, 32, 3, 2, tensors, 'field_stem.5');
  if (tensors['field_stem.7.weight']) {
    features = convolution(features, 16, 3, 2, tensors, 'field_stem.7');
    return normalize(dense(features, tensors, 'field_encoder.0'), tensors, 'field_encoder.1');
  }
  return normalize(channelProjection(features, tensors, 'field_encoder.0'), tensors, 'field_encoder.1');
}

// ConvTranspose3d with kernel 4, stride 2, padding 1 and native XYZ axes.
function transpose3d(input, side, tensors, prefix, relu) {
  const bias = tensors[prefix + '.bias'], weight = tensors[prefix + '.weight'];
  const inPoints = side ** 3, outSide = side * 2, outPoints = outSide ** 3;
  const inChannels = input.length / inPoints;
  const output = new Float32Array(bias.length * outPoints);
  for (let channel = 0; channel < bias.length; channel++) {
    output.fill(bias[channel], channel * outPoints, (channel + 1) * outPoints);
  }
  for (let src = 0; src < inChannels; src++) for (let x = 0; x < side; x++)
    for (let y = 0; y < side; y++) for (let z = 0; z < side; z++) {
      const value = input[src * inPoints + (x * side + y) * side + z];
      if (!value) continue;
      for (let dst = 0; dst < bias.length; dst++) {
        const offset = (src * bias.length + dst) * 64;
        for (let a = 0; a < 4; a++) {
          const ox = 2 * x + a - 1;
          if (ox < 0 || ox >= outSide) continue;
          for (let b = 0; b < 4; b++) {
            const oy = 2 * y + b - 1;
            if (oy < 0 || oy >= outSide) continue;
            for (let c = 0; c < 4; c++) {
              const oz = 2 * z + c - 1;
              if (oz >= 0 && oz < outSide)
                output[dst * outPoints + (ox * outSide + oy) * outSide + oz] +=
                  value * weight[offset + 16 * a + 4 * b + c];
            }
          }
        }
      }
    }
  if (relu) for (let i = 0; i < output.length; i++) output[i] = Math.max(0, output[i]);
  return output;
}

function decodeVolume(features, tensors) {
  if (tensors['planes.7.weight']) {
    features = transpose3d(features, 8, tensors, 'planes.3', true);
    features = transpose3d(features, 16, tensors, 'planes.5', true);
    features = transpose3d(features, 32, tensors, 'planes.7', false);
  } else {
    features = transpose3d(features, 16, tensors, 'planes.3', true);
    features = transpose3d(features, 32, tensors, 'planes.5', false);
  }
  const points = 64 ** 3, field = new Float32Array(points * 4);
  const vector = new Float32Array(8), hidden = new Float32Array(tensors['rgba.0.bias'].length);
  const logits = new Float32Array(4);
  for (let point = 0; point < points; point++) {
    for (let c = 0; c < 8; c++) vector[c] = features[c * points + point];
    project(vector, tensors['rgba.0.weight'], tensors['rgba.0.bias'], hidden, true);
    project(hidden, tensors['rgba.2.weight'], tensors['rgba.2.bias'], logits, false);
    for (let c = 0; c < 4; c++) field[point * 4 + c] = 1 / (1 + Math.exp(-logits[c]));
  }
  return field;
}

export function decodeCode(code, tensors) {
  if (code.length !== tensors['field_encoder.1.bias'].length || !code.every(Number.isFinite)) throw Error('Invalid latent vector');
  let features = channelProjection(code, tensors, 'planes.0', true);
  if (tensors['planes.3.weight']) return decodeVolume(features, tensors);
  features = convolution(upsample(features, 16), 32, 2, 1, tensors, 'planes.4');
  features = convolution(upsample(features, 32), 64, 2, 1, tensors, 'planes.7', false);
  // Convert channel-first 24 × 64² into the shared plane decoder's 3 × 64² × 8.
  const planes = new Float32Array(features.length);
  for (let plane = 0; plane < 3; plane++) {
    for (let point = 0; point < 64 ** 2; point++) {
      for (let channel = 0; channel < 8; channel++) {
        planes[(plane * 64 ** 2 + point) * 8 + channel] = features[(plane * 8 + channel) * 64 ** 2 + point];
      }
    }
  }
  return decodePlanes(planes, tensors);
}
