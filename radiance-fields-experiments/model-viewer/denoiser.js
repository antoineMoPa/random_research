const RADII = [1, 4];

export function project(input, weight, bias, output, relu) {
  for (let j = 0; j < output.length; j++) {
    let value = bias[j];
    const start = j * input.length;
    for (let i = 0; i < input.length; i++) value += input[i] * weight[start + i];
    output[j] = relu ? Math.max(0, value) : value;
  }
}

export function denoise(values, { side, channels, atlas, width }, parameter) {
  if (!width) return values;
  const strides = atlas ? [3 * side, 1] : [side * side, side, 1];
  const features = new Float32Array(channels * (1 + RADII.length));
  const hidden = new Float32Array(width);
  const mixed = new Float32Array(width);
  const residual = new Float32Array(channels);
  const result = new Float32Array(values.length);
  const offsets = new Int32Array(2 * strides.length);
  const [iw, ib, hw, hb, ow, ob] = [
    'input.weight', 'input.bias', 'hidden.weight', 'hidden.bias', 'output.weight', 'output.bias',
  ].map(parameter);
  for (let point = 0; point < values.length / channels; point++) {
    const center = point * channels;
    for (let c = 0; c < channels; c++) features[c] = values[center + c];
    for (let band = 0; band < RADII.length; band++) {
      const radius = RADII[band];
      for (let axis = 0; axis < strides.length; axis++) {
        const stride = strides[axis];
        const position = Math.floor(point / stride) % side;
        offsets[2 * axis] = -Math.min(radius, position) * stride * channels;
        offsets[2 * axis + 1] = Math.min(radius, side - position - 1) * stride * channels;
      }
      for (let c = 0; c < channels; c++) {
        let sum = 0;
        for (const offset of offsets) sum += values[center + offset + c];
        features[(band + 1) * channels + c] = sum / offsets.length;
      }
    }
    project(features, iw, ib, hidden, true);
    project(hidden, hw, hb, mixed, true);
    project(mixed, ow, ob, residual, false);
    for (let c = 0; c < channels; c++) {
      result[center + c] = Math.max(0, Math.min(1, values[center + c] + residual[c]));
    }
  }
  return result;
}
