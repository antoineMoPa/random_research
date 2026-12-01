import { DENSE_LAYER_COUNTS } from './settings.mjs?v=7';

export function createLossGraph(canvas) {
  const context = canvas.getContext('2d');
  let history = [], stride = 1, samples = 0, latest, steps = 0, peak = 0;

  function draw() {
    const { clientWidth: width, clientHeight: height } = canvas;
    if (width < 60 || height < 60) return;
    const scale = devicePixelRatio || 1;
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    context.setTransform(scale, 0, 0, scale, 0, 0);
    const left = 56, right = width - 12, top = 12, bottom = height - 26;
    const maximum = Math.max(peak * 1.1, 0.001);
    const x = batch => left + (batch - 1) * (right - left) / Math.max(1, steps - 1);
    const y = value => bottom - value * (bottom - top) / maximum;
    context.strokeStyle = '#303342';
    context.fillStyle = '#a8adbf';
    context.font = '11px ui-monospace, monospace';
    for (const value of [0, maximum / 2, maximum]) {
      context.beginPath();
      context.moveTo(left, y(value));
      context.lineTo(right, y(value));
      context.stroke();
      context.fillText(value.toFixed(4), 4, y(value) + 4);
    }
    if (steps > 1) context.fillText('1', left, bottom + 16);
    context.textAlign = 'right';
    context.fillText(`${steps.toLocaleString()} ${steps === 1 ? 'batch' : 'batches'}`, right, bottom + 16);
    canvas.setAttribute('aria-label', latest === undefined ? 'Training loss by batch. No batches yet.'
      : `Training loss by batch. Batch ${steps}, smoothed mean squared error ${latest.toFixed(5)}.`);
    if (latest === undefined) return;

    context.strokeStyle = context.fillStyle = '#c8ff83';
    context.lineWidth = 1.5;
    context.beginPath();
    context.moveTo(x(history[0].batch), y(history[0].value));
    for (const point of history) context.lineTo(x(point.batch), y(point.value));
    context.lineTo(x(steps), y(latest));
    context.stroke();
    context.fillRect(x(steps) - 1.5, y(latest) - 1.5, 3, 3);
  }

  new ResizeObserver(draw).observe(canvas);
  return {
    record(data) {
      steps = data.steps;
      latest = data.loss;
      for (const { batch, value } of data.history) {
        peak = Math.max(peak, value);
        const index = samples++;
        if (index % stride === 0) history.push({ batch, value, index });
        if (history.length >= 2048) {
          stride *= 2;
          history = history.filter(point => point.index % stride === 0);
        }
      }
      draw();
    },
    reset() {
      history = [];
      stride = 1;
      steps = peak = samples = 0;
      latest = undefined;
      draw();
    },
  };
}

const signedGray = (value, scale) => 128 + 127 * value / (scale + Math.abs(value));

function createImages(details) {
  const container = details.querySelector('.layer-images');
  const figures = new Map();
  function draw(label, data, columns, { bias, positive = false, matrix = false } = {}) {
    if (!details.open) return;
    let figure = figures.get(label);
    if (!figure) {
      const element = document.createElement('figure');
      const caption = document.createElement('figcaption');
      const canvas = document.createElement('canvas');
      canvas.setAttribute('role', 'img');
      element.append(caption, canvas);
      container.append(element);
      figure = { caption, canvas, context: canvas.getContext('2d') };
      figures.set(label, figure);
    }

    const rows = data.length / columns;
    const width = columns + Number(Boolean(bias));
    const { canvas, caption, context } = figure;
    const description = `${label} (${width} × ${rows})`;
    caption.textContent = description;
    canvas.setAttribute('aria-label', description + (bias ? '. Bias is in the last column.' : ''));
    canvas.className = matrix ? 'layer-matrix' : rows === 1 ? 'layer-strip' : 'layer-grid';
    canvas.width = width;
    canvas.height = rows;

    const image = context.createImageData(width, rows);
    for (let row = 0; row < rows; row++) {
      for (let column = 0; column < width; column++) {
        const index = 4 * (row * width + column);
        const value = column === columns ? bias[row] : data[row * columns + column];
        const gray = positive ? 255 * value : signedGray(value, 0.2);
        image.data[index] = image.data[index + 1] = image.data[index + 2] = gray;
        image.data[index + 3] = 255;
      }
    }
    context.putImageData(image, 0, 0);
  }
  draw.clear = () => { figures.clear(); container.replaceChildren(); };
  return draw;
}

export function createLayerImages(activationDetails, weightDetails) {
  const drawActivation = createImages(activationDetails);
  const drawWeight = createImages(weightDetails);
  const activationNames = {
    coordinates: 'XYZ coordinates',
    position: 'Learned coordinate features',
    features: 'Attention residual output',
    normalizedFeatures: 'LayerNorm output',
    features2: 'Second attention residual output',
    normalizedFeatures2: 'Second LayerNorm output',
    ...Object.fromEntries(DENSE_LAYER_COUNTS.map(index => ['hidden' + index, 'Hidden activation ' + index])),
    output: 'Signed distance, red, green, blue, alpha',
  };
  const weightNames = {
    position: 'Coordinate projection',
    'qkv.attention.query': 'Query projection',
    'qkv.attention.key': 'Key projection',
    'qkv.attention.value': 'Value projection',
    'qkv.attention.output': 'Attention output projection',
    'qkv2.attention.query': 'Second query projection',
    'qkv2.attention.key': 'Second key projection',
    'qkv2.attention.value': 'Second value projection',
    'qkv2.attention.output': 'Second attention output projection',
    ...Object.fromEntries(DENSE_LAYER_COUNTS.map(index => ['hidden' + index, 'Hidden ' + index])),
    field: 'Distance and RGBA output',
  };
  return {
    reset() { drawActivation.clear(); drawWeight.clear(); },
    activations(values) {
      for (const [key, { shape, data }] of Object.entries(values)) {
        drawActivation(activationNames[key], data, shape.at(-1), {
          positive: key === 'position' || key.startsWith('hidden'),
        });
      }
    },
    weights(parameters) {
      const map = new Map(parameters.map(item => [item.name, item]));
      for (const [key, label] of Object.entries(weightNames)) {
        const parameter = map.get(key + '.weights');
        if (!parameter) continue;
        const { data, shape } = parameter;
        drawWeight(label, data, shape.at(-1), { bias: map.get(key + '.bias')?.data, matrix: key.startsWith('qkv.') || key.startsWith('qkv2.') });
      }
      for (const [key, label] of [['norm1', 'LayerNorm'], ['norm2', 'Second LayerNorm']]) {
        for (const name of ['gain', 'bias']) {
          const parameter = map.get(key + '.' + name);
          if (parameter) drawWeight(label + ' ' + name, parameter.data, parameter.shape.at(-1));
        }
      }
    },
  };
}
