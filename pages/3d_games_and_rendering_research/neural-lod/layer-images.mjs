import { ACTIVATION, ACTIVATION_NAME, BINS, attentionShape, createNetwork } from './network.mjs?v=10';
import { COMPONENTS } from './rays.mjs?v=10';

const raySlots = COMPONENTS.length;
const inputSize = raySlots * BINS;
const signedGray = (value, scale) => 128 + 127 * value / (scale + Math.abs(value));

function createImageList(container) {
  const figures = new Map();

  function draw({ label, columns, rows, values, bias, scale, matrix = false }) {
    let figure = figures.get(label);
    if (!figure) {
      const element = document.createElement('figure');
      const caption = document.createElement('figcaption');
      const canvas = document.createElement('canvas');
      canvas.className = matrix ? 'layer-matrix' : rows === 1 ? 'layer-strip' : 'layer-grid';
      canvas.setAttribute('role', 'img');
      element.append(caption, canvas);
      container.append(element);
      figure = { canvas, caption, context: canvas.getContext('2d') };
      figures.set(label, figure);
    }
    const width = columns + Number(Boolean(bias));
    const previewWidth = Math.min(512, width);
    const previewHeight = Math.min(128, rows);
    const { canvas, caption, context } = figure;
    if (canvas.width !== previewWidth) canvas.width = previewWidth;
    if (canvas.height !== previewHeight) canvas.height = previewHeight;
    const description = `${label} · ${width} × ${rows}`;
    caption.textContent = description;
    canvas.setAttribute('aria-label', description + (bias ? '. Bias in the last column.' : '.'));

    const image = context.createImageData(previewWidth, previewHeight);
    for (let y = 0; y < previewHeight; y++) {
      const row = Math.round(y * (rows - 1) / Math.max(1, previewHeight - 1));
      for (let x = 0; x < previewWidth; x++) {
        const column = Math.round(x * (width - 1) / Math.max(1, previewWidth - 1));
        const value = column === columns ? bias[row] : values[row * columns + column];
        const gray = scale(value);
        const offset = (y * previewWidth + x) * 4;
        image.data[offset] = image.data[offset + 1] = image.data[offset + 2] = gray;
        image.data[offset + 3] = 255;
      }
    }
    context.putImageData(image, 0, 0);
  }

  function clear() {
    figures.clear();
    container.replaceChildren();
  }

  return { draw, clear };
}

export function createLayerInspector(activationDetails, weightDetails) {
  const activations = createImageList(activationDetails.querySelector('.layer-images'));
  const weights = createImageList(weightDetails.querySelector('.layer-images'));
  let configuration, ray, snapshot, inferenceModel, loadedSnapshot;

  function modelForInspection() {
    const { variant, hiddenSize, attentionSize } = configuration;
    if (!inferenceModel) inferenceModel = createNetwork(variant, hiddenSize, attentionSize);
    if (snapshot && snapshot !== loadedSnapshot) {
      inferenceModel.loadWeights(snapshot);
      loadedSnapshot = snapshot;
    }
    return inferenceModel;
  }

  function drawActivations() {
    if (!activationDetails.open || !configuration || !ray) return;
    const { variant, hiddenSize } = configuration;
    const { features, fourierFeatures, hiddenValues, secondValues, logits, rgba } = modelForInspection().inspectActivations(ray);
    const label = ACTIVATION_NAME[variant.activation];
    const hiddenScale = {
      [ACTIVATION.RELU]: value => 255 * value / (1 + value),
      [ACTIVATION.SIGMOID]: value => 255 * value,
      [ACTIVATION.SOFTMAX]: value => 255 * value / (value + 1 / hiddenSize),
    }[variant.activation];
    activations.draw({ label: 'LayerNorm output', columns: BINS, rows: raySlots, values: features, scale: value => signedGray(value, 0.25) });
    if (fourierFeatures) {
      activations.draw({ label: 'Fourier features', columns: BINS, rows: raySlots, values: fourierFeatures, scale: value => signedGray(value, 0.25) });
    }
    activations.draw({ label: `Hidden 1 · ${label}`, columns: hiddenSize, rows: 1, values: hiddenValues, scale: hiddenScale });
    if (secondValues) {
      activations.draw({ label: `Hidden 2 · ${label}`, columns: hiddenSize, rows: 1, values: secondValues, scale: hiddenScale });
    }
    activations.draw({ label: 'RGBA logits', columns: rgba.length, rows: 1, values: logits, scale: value => signedGray(value, 2) });
    activations.draw({ label: 'RGBA outputs', columns: rgba.length, rows: 1, values: rgba, scale: value => 255 * value });
  }

  function drawWeights() {
    if (!weightDetails.open || !configuration) return;
    const { variant, hiddenSize, attentionSize } = configuration;
    if (!snapshot) {
      snapshot = modelForInspection().snapshot();
      loadedSnapshot = snapshot;
    }

    function draw(label, key, columns, rows, options = {}) {
      weights.draw({
        label, columns, rows, values: snapshot[key], bias: snapshot[options.bias],
        scale: value => signedGray(value, options.matrix ? 0.02 : 0.2), matrix: options.matrix,
      });
    }

    const skipLayer = variant.inputSkipToSecond ? 2 : 1;
    if (snapshot.query) {
      for (const [label, name] of [['Query projection', 'query'], ['Key projection', 'key'], ['Value projection', 'value']]) {
        draw(label, name, BINS, attentionSize, { matrix: true });
      }
      draw('Attention output projection', 'attentionOutput', attentionSize, BINS, { matrix: true });
    }
    if (snapshot.attention) {
      const { count, size } = attentionShape(variant, attentionSize);
      const entries = size ** 2;
      for (let head = 0; head < count; head++) {
        weights.draw({
          label: count === 1 ? 'Attention matrix' : 'Attention matrix · Head ' + (head + 1),
          columns: size, rows: size, values: snapshot.attention.subarray(head * entries, (head + 1) * entries),
          scale: value => signedGray(value, 0.02), matrix: true,
        });
      }
    }
    if (snapshot.scoreSkip) draw('Attention scores → Hidden 1', 'scoreSkip', snapshot.scoreSkip.length / hiddenSize, hiddenSize);
    draw('LayerNorm output → Hidden 1', 'hidden', inputSize, hiddenSize, { bias: 'hiddenBias' });
    draw(`${variant.fourier ? 'Fourier features' : 'Encoded ray'} → Hidden ${skipLayer}`, 'rawSkip', inputSize, hiddenSize);
    if (snapshot.hiddenRay) draw('Raw ray input → Hidden 1', 'hiddenRay', raySlots, hiddenSize);
    if (snapshot.secondDense) {
      draw('Hidden 1 → Hidden 2', 'secondDense', hiddenSize, hiddenSize, { bias: 'secondBias' });
      if (snapshot.secondSkip) draw('Fourier features → Hidden 2', 'secondSkip', inputSize, hiddenSize);
    }
    draw(`Hidden ${variant.secondHidden ? 2 : 1} → RGBA logits`, 'output', hiddenSize, snapshot.outputBias.length, { bias: 'outputBias' });
  }

  activationDetails.addEventListener('toggle', drawActivations);
  weightDetails.addEventListener('toggle', drawWeights);

  return {
    reset(variant, hiddenSize, attentionSize) {
      configuration = { variant, hiddenSize, attentionSize };
      snapshot = inferenceModel = loadedSnapshot = undefined;
      activations.clear();
      weights.clear();
      drawActivations();
      drawWeights();
    },
    setWeights(values) {
      snapshot = values;
      drawWeights();
    },
    setRay(value) {
      ray = value;
      drawActivations();
    },
  };
}
