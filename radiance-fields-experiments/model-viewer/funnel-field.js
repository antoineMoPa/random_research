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

export function imageCode(image, tensors, generatedViews = null) {
  let features = coordinates(image, 3, 2, true);
  features = convolution(features, 64, 2, 1, tensors, 'image_encoder.0.1');
  features = convolution(features, 64, 2, 2, tensors, 'image_encoder.0.3');
  features = convolution(features, 32, 2, 2, tensors, 'image_encoder.0.5');
  if (tensors['image_encoder.0.7.weight']) {
    features = convolution(features, 16, 2, 1, tensors, 'image_encoder.0.7');
  }
  const viewPrefix = ['image_encoder.0.7', 'image_encoder.0.9'].find(
    prefix => tensors[prefix + '.view_head.weight']);
  if (viewPrefix) {
    const views = convolution(features, 16, 2, 1, tensors, viewPrefix + '.view_head', false);
    if (tensors[viewPrefix + '.global_down.weight']) {
      const globalHidden = dense(features, tensors, viewPrefix + '.global_down', true);
      const globalViews = dense(globalHidden, tensors, viewPrefix + '.global_up');
      for (let i = 0; i < views.length; i++) views[i] += globalViews[i];
    }
    for (let i = 0; i < views.length; i++) views[i] = 1 / (1 + Math.exp(-views[i]));
    if (generatedViews) generatedViews.values = views;
    const correction = convolution(views, 16, 2, 1, tensors, viewPrefix + '.feedback', false);
    for (let i = 0; i < features.length; i++) features[i] += correction[i];
  }
  const code = normalize(channelProjection(features, tensors, 'image_encoder.1'), tensors, 'image_encoder.2');
  if (tensors['image_encoder.3.down.weight']) {
    const hidden = dense(code, tensors, 'image_encoder.3.down', true);
    const correction = dense(hidden, tensors, 'image_encoder.3.up');
    for (let i = 0; i < code.length; i++) code[i] += correction[i];
  }
  const denoisePrefix = ['image_encoder.3', 'image_encoder.4'].find(
    prefix => tensors[prefix + '.denoise_down.weight']);
  if (denoisePrefix) {
    for (let step = 0; step < 2; step++) {
      const hidden = dense(code, tensors, denoisePrefix + '.denoise_down', true);
      const correction = dense(hidden, tensors, denoisePrefix + '.denoise_up');
      for (let i = 0; i < code.length; i++) code[i] += correction[i];
    }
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


function renderSourceResidual(field, right, up, forward) {
  const side = 32, steps = 32, output = new Float32Array(side*side*4);
  const value = new Float64Array(4);
  for (let row = 0; row < side; row++) for (let col = 0; col < side; col++) {
    const u = ((col+.5)*2/side-1)*1.08, v = ((row+.5)*2/side-1)*1.08;
    const origin = right.map((axis,i) => u*axis + v*up[i] - 3*forward[i]);
    let entry = -Infinity, end = Infinity;
    for (let i = 0; i < 3; i++) {
      const a = (-1-origin[i])/forward[i], b = (1-origin[i])/forward[i];
      entry = Math.max(entry,Math.min(a,b)); end = Math.min(end,Math.max(a,b));
    }
    if (end <= entry) continue;
    const delta = (end-entry)/steps;
    let remaining = 1, r = 0, g = 0, b = 0;
    for (let step = 0; step < steps; step++) {
      const distance = entry+(step+.5)*delta;
      const x = (origin[0]+distance*forward[0]+1)*31.5;
      const y = (origin[1]+distance*forward[1]+1)*31.5;
      const z = (origin[2]+distance*forward[2]+1)*31.5;
      const x0 = Math.floor(x), y0 = Math.floor(y), z0 = Math.floor(z);
      const dx = x-x0, dy = y-y0, dz = z-z0;
      value.fill(0);
      for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) for (let k = 0; k < 2; k++) {
        const ix = x0+i, iy = y0+j, iz = z0+k;
        if (ix<0 || ix>=64 || iy<0 || iy>=64 || iz<0 || iz>=64) continue;
        const weight = (i?dx:1-dx)*(j?dy:1-dy)*(k?dz:1-dz);
        const index = 4*(4096*ix+64*iy+iz);
        for (let c = 0; c < 4; c++) value[c] += weight*field[index+c];
      }
      const alpha = -Math.expm1(Math.log1p(-Math.max(0,Math.min(1-1e-6,value[3])))*delta*31.5);
      const weight = remaining*alpha;
      r += weight*value[0]; g += weight*value[1]; b += weight*value[2];
      remaining *= 1-alpha+1e-10;
    }
    const offset = 4*(row*side+col);
    output[offset] = r+(remaining-1)*BACKGROUND[0];
    output[offset+1] = g+(remaining-1)*BACKGROUND[1];
    output[offset+2] = b+(remaining-1)*BACKGROUND[2];
    output[offset+3] = 1-remaining;
  }
  return output;
}


export function sourceVoxelFeedback(field, image, tensors) {
  const prefix = 'image_feedback';
  if (!tensors[prefix + '.down.weight']) return field;
  const yaw = 139 * Math.PI / 180, pitch = 35.26438968 * Math.PI / 180;
  const right = [Math.cos(yaw), 0, -Math.sin(yaw)];
  const up = [-Math.sin(yaw)*Math.sin(pitch), Math.cos(pitch), -Math.cos(yaw)*Math.sin(pitch)];
  const forward = [-Math.sin(yaw)*Math.cos(pitch), -Math.sin(pitch), -Math.cos(yaw)*Math.cos(pitch)];
  const down = tensors[prefix + '.down.weight'], downBias = tensors[prefix + '.down.bias'];
  const upWeight = tensors[prefix + '.up.weight'], upBias = tensors[prefix + '.up.bias'];
  const inputs = down.length/downBias.length;
  const features = new Float32Array(inputs), hidden = new Float32Array(downBias.length);
  const rendered = inputs === 13 ? renderSourceResidual(field,right,up,forward) : null;
  const correction = new Float32Array(4);
  const output = new Float32Array(field.length);
  const dot = (vector, x, y, z) => vector[0]*x + vector[1]*y + vector[2]*z;
  const sample = (row, col, channel) => row >= 0 && row < 64 && col >= 0 && col < 64
    ? image[(row*64 + col)*3 + channel] - BACKGROUND[channel] : 0;
  for (let ix = 0; ix < 64; ix++) for (let iy = 0; iy < 64; iy++) for (let iz = 0; iz < 64; iz++) {
    const x = 2*ix/63-1, y = 2*iy/63-1, z = 2*iz/63-1;
    const offset = 4*(4096*ix + 64*iy + iz);
    const px = (dot(right,x,y,z)/1.08+1)*32-.5;
    const py = (dot(up,x,y,z)/1.08+1)*32-.5;
    const x0 = Math.floor(px), y0 = Math.floor(py), dx = px-x0, dy = py-y0;
    for (let c = 0; c < 4; c++) features[c] = field[offset+c];
    let foreground = 0;
    for (let c = 0; c < 3; c++) {
      const top = sample(y0,x0,c)*(1-dx) + sample(y0,x0+1,c)*dx;
      const bottom = sample(y0+1,x0,c)*(1-dx) + sample(y0+1,x0+1,c)*dx;
      features[4+c] = top*(1-dy) + bottom*dy;
      foreground = Math.max(foreground, Math.abs(features[4+c]));
    }
    features[7] = foreground;
    features[8] = dot(forward,x,y,z)/Math.sqrt(3);
    if (rendered) {
      const rx = (dot(right,x,y,z)/1.08+1)*16-.5, ry = (dot(up,x,y,z)/1.08+1)*16-.5;
      const x1 = Math.floor(rx), y1 = Math.floor(ry), sx = rx-x1, sy = ry-y1;
      const fromRender = (row,col,c) => row>=0 && row<32 && col>=0 && col<32 ? rendered[(row*32+col)*4+c] : 0;
      for (let c = 0; c < 4; c++) {
        const top = fromRender(y1,x1,c)*(1-sx)+fromRender(y1,x1+1,c)*sx;
        const bottom = fromRender(y1+1,x1,c)*(1-sx)+fromRender(y1+1,x1+1,c)*sx;
        const value = top*(1-sy)+bottom*sy;
        features[9+c] = c<3 ? features[4+c]-value : value;
      }
    }
    project(features, down, downBias, hidden, true);
    project(hidden, upWeight, upBias, correction, false);
    for (let c = 0; c < 4; c++) {
      const value = Math.max(1e-6, Math.min(1-1e-6, field[offset+c]));
      const logit = Math.log(value/(1-value)) + 2*Math.tanh(correction[c]);
      output[offset+c] = 1/(1+Math.exp(-logit));
    }
  }
  return output;
}


export function latentViewFeedback(field, code, tensors) {
  const prefix = 'latent_view_feedback';
  if (!tensors[prefix + '.view_down.weight']) return field;
  const hiddenView = dense(code, tensors, prefix + '.view_down', true);
  const views = dense(hiddenView, tensors, prefix + '.view_up');
  for (let i = 0; i < views.length; i++) views[i] = 1/(1+Math.exp(-views[i]));
  return applyViewVoxelFeedback(field, views, tensors, prefix);
}

export function preViewVoxelFeedback(field, views, tensors) {
  const prefix = 'pre_view_voxel';
  if (!tensors[prefix + '.field_down.weight']) return field;
  if (!views) throw Error('Missing pre-latent view maps.');
  return applyViewVoxelFeedback(field, views, tensors, prefix);
}

function applyViewVoxelFeedback(field, views, tensors, prefix) {
  const count = views.length/(4*16*16);
  const features = new Float32Array(4+4*count), hidden = new Float32Array(16), correction = new Float32Array(4);
  const output = new Float32Array(field.length);
  function sample(view, channel, row, col) {
    return row >= 0 && row < 16 && col >= 0 && col < 16
      ? views[((view*4+channel)*16+row)*16+col] : 0;
  }
  function lift(view, u, v) {
    const px = (u/1.08+1)*8-.5, py = (v/1.08+1)*8-.5;
    const x0 = Math.floor(px), y0 = Math.floor(py), dx = px-x0, dy = py-y0;
    for (let c = 0; c < 4; c++) {
      const top = sample(view,c,y0,x0)*(1-dx) + sample(view,c,y0,x0+1)*dx;
      const bottom = sample(view,c,y0+1,x0)*(1-dx) + sample(view,c,y0+1,x0+1)*dx;
      features[4+view*4+c] = top*(1-dy) + bottom*dy;
    }
  }
  for (let ix = 0; ix < 64; ix++) for (let iy = 0; iy < 64; iy++) for (let iz = 0; iz < 64; iz++) {
    const x = 2*ix/63-1, y = 2*iy/63-1, z = 2*iz/63-1;
    const offset = 4*(4096*ix + 64*iy + iz);
    features.set(field.subarray(offset, offset+4),0);
    lift(0,x,y); lift(1,-z,y); lift(2,x,-z);
    if (count === 6) { lift(3,-x,y); lift(4,z,y); lift(5,x,z); }
    project(features, tensors[prefix + '.field_down.weight'], tensors[prefix + '.field_down.bias'], hidden, true);
    project(hidden, tensors[prefix + '.field_up.weight'], tensors[prefix + '.field_up.bias'], correction, false);
    for (let c = 0; c < 4; c++) {
      const value = Math.max(1e-6, Math.min(1-1e-6, field[offset+c]));
      const logit = Math.log(value/(1-value)) + 2*Math.tanh(correction[c]);
      output[offset+c] = 1/(1+Math.exp(-logit));
    }
  }
  return output;
}


export function spatialDenoise(field, tensors) {
  const setting = tensors['image_denoise.strength'];
  if (!setting) return field;
  const t = setting[0], result = new Float32Array(field.length);
  for (let x = 0; x < 64; x++) for (let y = 0; y < 64; y++) for (let z = 0; z < 64; z++) {
    const offset = 4*(4096*x + 64*y + z);
    let count = 0, r = 0, g = 0, b = 0, a = 0;
    for (let i = Math.max(0,x-1); i <= Math.min(63,x+1); i++)
      for (let j = Math.max(0,y-1); j <= Math.min(63,y+1); j++)
        for (let k = Math.max(0,z-1); k <= Math.min(63,z+1); k++) {
          const index = 4*(4096*i + 64*j + k), alpha = field[index+3];
          count++; a += alpha;
          r += field[index]*alpha; g += field[index+1]*alpha; b += field[index+2]*alpha;
        }
    const originalAlpha = field[offset+3];
    const opacity = (1-t)*originalAlpha + t*a/count;
    const denominator = Math.max(1e-5, opacity);
    result[offset] = Math.min(1, Math.max(0, ((1-t)*field[offset]*originalAlpha + t*r/count)/denominator));
    result[offset+1] = Math.min(1, Math.max(0, ((1-t)*field[offset+1]*originalAlpha + t*g/count)/denominator));
    result[offset+2] = Math.min(1, Math.max(0, ((1-t)*field[offset+2]*originalAlpha + t*b/count)/denominator));
    result[offset+3] = opacity;
  }
  return result;
}
