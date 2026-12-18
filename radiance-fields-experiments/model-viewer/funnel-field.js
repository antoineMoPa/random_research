// Stride-one/stride-two convolutions and bilinear upsampling from 000125.py.
import { dense, normalize, decodePlanes } from './latent-field.js';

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

export function imageCode(image, tensors) {
  let features = coordinates(image, 3, 2, true);
  features = convolution(features, 64, 2, 1, tensors, 'image_encoder.0.1');
  features = convolution(features, 64, 2, 2, tensors, 'image_encoder.0.3');
  features = convolution(features, 32, 2, 2, tensors, 'image_encoder.0.5');
  return normalize(dense(features, tensors, 'image_encoder.1'), tensors, 'image_encoder.2');
}

export function fieldCode(field, tensors) {
  let features = coordinates(field, 4, 3);
  features = convolution(features, 64, 3, 1, tensors, 'field_stem.1');
  features = convolution(features, 64, 3, 2, tensors, 'field_stem.3');
  features = convolution(features, 32, 3, 2, tensors, 'field_stem.5');
  features = convolution(features, 16, 3, 2, tensors, 'field_stem.7');
  return normalize(dense(features, tensors, 'field_encoder.0'), tensors, 'field_encoder.1');
}

export function decodeCode(code, tensors) {
  if (code.length !== tensors['field_encoder.1.bias'].length || !code.every(Number.isFinite)) throw Error('Invalid latent vector');
  let features = dense(code, tensors, 'planes.0', true);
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
