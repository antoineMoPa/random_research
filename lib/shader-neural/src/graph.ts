export type Shape = readonly number[];
export type TensorBatch<T extends Shape = Shape> = {
  data: Float32Array;
  shape: readonly [number, ...T];
};

type AttentionOptions = { heads?: number; headWidth: number; bias?: boolean };
type BilinearOptions = { coordinates: string; softmax?: boolean; valueScale?: number };
type FourierOptions = { frequencies: number[][]; amplitude: number };
type DenseOptions = { units: number; bias?: boolean; fanIn?: number; zeroWeights?: boolean };
type LayerNormOptions = { epsilon?: number; affine?: boolean; scale?: number };
export type Layer =
  | ({ kind: 'dense' } & DenseOptions)
  | { kind: 'relu' | 'sigmoid' | 'flatten' }
  | { kind: 'softmax' }
  | ({ kind: 'layerNorm'; epsilon: number } & LayerNormOptions)
  | { kind: 'dropout'; rate: number }
  | { kind: 'rayBins'; bins: number }
  | { kind: 'addFrom' | 'concatFrom' | 'from'; name: string }
  | ({ kind: 'bilinearAttention' } & BilinearOptions)
  | ({ kind: 'fourierFeatures' } & FourierOptions)
  | { kind: 'selfAttention'; options: AttentionOptions }
  | { kind: 'transformer'; options: AttentionOptions & { feedForwardWidth: number } };

export const dense = (options: DenseOptions): Layer => ({ ...options, kind: 'dense' });
export const relu = (): Layer => ({ kind: 'relu' });
export const softmax = (): Layer => ({ kind: 'softmax' });
export const fourierFeatures = (options: FourierOptions): Layer => ({ ...options, kind: 'fourierFeatures' });
export const sigmoid = (): Layer => ({ kind: 'sigmoid' });
export const flatten = (): Layer => ({ kind: 'flatten' });
export const layerNorm = ({ epsilon = 1e-5, ...options }: LayerNormOptions = {}): Layer => ({ ...options, kind: 'layerNorm', epsilon });
export const dropout = ({ rate }: { rate: number }): Layer => ({ kind: 'dropout', rate });
export const rayBins = ({ bins }: { bins: number }): Layer => ({ kind: 'rayBins', bins });
export const from = (name: string): Layer => ({ kind: 'from', name });
export const bilinearAttention = (options: BilinearOptions): Layer => ({ ...options, kind: 'bilinearAttention' });
export const addFrom = (name: string): Layer => ({ kind: 'addFrom', name });
export const concatFrom = (name: string): Layer => ({ kind: 'concatFrom', name });
export const selfAttention = (options: AttentionOptions): Layer => ({ kind: 'selfAttention', options });
export const transformer = (options: AttentionOptions & { feedForwardWidth: number }): Layer => ({ kind: 'transformer', options });

type Op =
  | { kind: 'input' | 'relu' | 'sigmoid' | 'flatten' | 'add' | 'concat' }
  | { kind: 'dense'; inputWidth: number; units: number; weights: number; bias: number | null }
  | { kind: 'layerNorm'; width: number; epsilon: number; scale: number; gain: number | null; bias: number | null }
  | { kind: 'dropout'; rate: number }
  | { kind: 'rayBins'; bins: number }
  | { kind: 'scores' | 'mix'; tokens: number; heads: number; headWidth: number; scale: number }
  | ({ kind: 'fourierFeatures'; bands: number } & FourierOptions)
  | { kind: 'softmax'; width: number };

export type Node = Op & { inputs: number[]; shape: Shape; size: number };
export type Parameter = { name: string; shape: Shape; offset: number; size: number; fanIn?: number; fill?: number };
export type Graph = {
  nodes: Node[];
  parameters: Parameter[];
  taps: Record<string, number>;
  output: number;
  weightCount: number;
};
type LayerOptions = { id?: string; save?: { scores?: string } };
export type Entry = { layer: Layer; options: LayerOptions } | { save: string };

export const sizeOf = (shape: Shape) => shape.reduce((size, dimension) => size * dimension, 1);
export const shapeEquals = (a: Shape, b: Shape) => a.length === b.length && a.every((value, i) => value === b[i]);

function dimension(value: number, label: string, minimum = 1) {
  if (!Number.isSafeInteger(value) || value < minimum) throw new Error(label + ' must be an integer ≥ ' + minimum);
  return value;
}

export function buildGraph(inputShape: Shape, entries: Entry[]): Graph {
  if (!inputShape.length) throw new Error('The input needs at least one dimension');
  inputShape.forEach(value => dimension(value, 'Input dimension'));
  const nodes: Node[] = [];
  const parameters: Parameter[] = [];
  const taps: Record<string, number> = Object.create(null);
  const ids = new Set<string>();
  let weightCount = 0;

  function node(op: Op, shape: Shape, ...inputs: number[]) {
    nodes.push({ ...op, shape, inputs, size: sizeOf(shape) });
    return nodes.length - 1;
  }

  function parameter(name: string, shape: Shape, settings: { fanIn?: number; fill?: number } = {}) {
    const size = sizeOf(shape);
    const offset = weightCount;
    parameters.push({ name, shape, offset, size, ...settings });
    weightCount += size;
    return offset;
  }

  function denseNode(input: number, id: string, { units, bias = true, fanIn, zeroWeights = false }: DenseOptions) {
    dimension(units, 'Dense units');
    const shape = nodes[input].shape;
    const inputWidth = shape[shape.length - 1];
    fanIn ??= inputWidth;
    if (!Number.isFinite(fanIn) || fanIn <= 0) throw new Error('Dense fan-in must be positive');
    return node({
      kind: 'dense', inputWidth, units,
      weights: parameter(id + '.weights', [units, inputWidth], zeroWeights ? {} : { fanIn }),
      bias: bias ? parameter(id + '.bias', [units]) : null,
    }, [...shape.slice(0, -1), units], input);
  }

  function normNode(input: number, id: string, { epsilon = 1e-5, affine = true, scale = 1 }: LayerNormOptions = {}) {
    if (!Number.isFinite(epsilon) || epsilon <= 0) throw new Error('LayerNorm epsilon must be positive');
    if (!Number.isFinite(scale)) throw new Error('LayerNorm scale must be finite');
    const shape = nodes[input].shape;
    const width = shape[shape.length - 1];
    return node({
      kind: 'layerNorm', width, epsilon, scale,
      gain: affine ? parameter(id + '.gain', [width], { fill: 1 }) : null,
      bias: affine ? parameter(id + '.bias', [width]) : null,
    }, shape, input);
  }

  function attentionMix(query: number, key: number, value: number, heads: number, useSoftmax = true, valueScale = 1) {
    const [tokens, keyWidth] = nodes[query].shape;
    const scoreShape = [heads, tokens, tokens];
    const headWidth = keyWidth / heads;
    const scale = useSoftmax ? 1 / Math.sqrt(headWidth) : 1;
    const scores = node({ kind: 'scores', heads, headWidth, tokens, scale }, scoreShape, query, key);
    const probabilities = useSoftmax ? node({ kind: 'softmax', width: tokens }, scoreShape, scores) : scores;
    const valueShape = nodes[value].shape;
    const output = node({ kind: 'mix', heads, headWidth: valueShape[1] / heads, tokens, scale: valueScale }, valueShape, probabilities, value);
    return { output, scores };
  }

  function attentionNode(input: number, { heads = 1, headWidth, bias = true }: AttentionOptions, id: string) {
    const shape = nodes[input].shape;
    if (shape.length !== 2) throw new Error('Attention expects [tokens, features]');
    const width = dimension(heads, 'Attention heads') * dimension(headWidth, 'Attention head width');
    const q = denseNode(input, id + '.query', { units: width, bias });
    const k = denseNode(input, id + '.key', { units: width, bias });
    const v = denseNode(input, id + '.value', { units: width, bias });
    const { output, scores } = attentionMix(q, k, v, heads);
    return { output: denseNode(output, id + '.output', { units: shape[1], bias }), scores };
  }

  function savedTensor(name: string) {
    if (!Object.hasOwn(taps, name)) throw new Error('Unknown saved tensor ' + name);
    return taps[name];
  }

  function save(name: string, index: number) {
    if (!name || Object.hasOwn(taps, name)) throw new Error('Invalid or duplicate tensor name ' + name);
    taps[name] = index;
  }

  let current = node({ kind: 'input' }, [...inputShape]);
  entries.forEach((entry, index) => {
    if ('save' in entry) {
      save(entry.save, current);
      return;
    }
    const { layer, options } = entry;
    const id = options.id ?? 'layer' + index;
    if (!/^[a-zA-Z0-9_-]+$/.test(id) || ids.has(id)) throw new Error('Invalid or duplicate layer ID ' + id);
    ids.add(id);
    if (options.save?.scores && layer.kind !== 'selfAttention' && layer.kind !== 'transformer' && layer.kind !== 'bilinearAttention') {
      throw new Error('Only attention layers expose scores');
    }
    const { shape, size } = nodes[current];
    switch (layer.kind) {
      case 'dense':
        current = denseNode(current, id, layer);
        break;
      case 'layerNorm':
        current = normNode(current, id, layer);
        break;
      case 'dropout':
        if (!Number.isFinite(layer.rate) || layer.rate < 0 || layer.rate >= 1) throw new Error('Dropout rate must be in [0, 1)');
        current = node(layer, shape, current);
        break;
      case 'rayBins':
        if (shape.length !== 1) throw new Error('rayBins expects a vector');
        current = node(layer, [size, dimension(layer.bins, 'Ray bins', 2)], current);
        break;
      case 'softmax':
        current = node({ kind: 'softmax', width: shape.at(-1)! }, shape, current);
        break;
      case 'fourierFeatures': {
        const { frequencies, amplitude } = layer;
        const bands = frequencies[0]?.length;
        if (shape.length !== 1 || frequencies.length !== size || !bands || !Number.isFinite(amplitude) ||
            frequencies.some(row => row.length !== bands || !row.every(Number.isFinite))) {
          throw new Error('Fourier features need equal frequency counts for each input coordinate');
        }
        const radians = frequencies.map(row => row.map(value => value * Math.PI));
        current = node({ kind: 'fourierFeatures', frequencies: radians, amplitude, bands }, [size, 2 * bands], current);
        break;
      }
      case 'flatten':
        current = node(layer, [size], current);
        break;
      case 'relu':
      case 'sigmoid':
        current = node(layer, shape, current);
        break;
      case 'from':
        current = savedTensor(layer.name);
        break;
      case 'addFrom':
      case 'concatFrom': {
        const saved = savedTensor(layer.name);
        if (layer.kind === 'addFrom') {
          if (!shapeEquals(shape, nodes[saved].shape)) throw new Error('Residual shapes must match');
          current = node({ kind: 'add' }, shape, current, saved);
        } else {
          if (shape.length !== 1) throw new Error('Concatenate into a vector using flatten() first');
          current = node({ kind: 'concat' }, [size + nodes[saved].size], current, saved);
        }
        break;
      }
      case 'bilinearAttention': {
        const queries = savedTensor(layer.coordinates);
        const queryShape = nodes[queries].shape;
        if (shape.length !== 2 || queryShape.length !== 2 || shape[0] !== queryShape[0]) {
          throw new Error('Bilinear attention expects matching coordinate and value token counts');
        }
        if (layer.valueScale !== undefined && !Number.isFinite(layer.valueScale)) throw new Error('Invalid attention value scale');
        // Project keys so the score is qᵀ W k.
        const keys = denseNode(queries, id + '.matrix', { units: queryShape[1], bias: false, zeroWeights: true });
        const { output, scores } = attentionMix(queries, keys, current, 1, layer.softmax, layer.valueScale);
        if (options.save?.scores) save(options.save.scores, scores);
        current = output;
        break;
      }
      case 'selfAttention':
      case 'transformer': {
        const attention = attentionNode(current, layer.options, id + '.attention');
        if (options.save?.scores) save(options.save.scores, attention.scores);
        if (layer.kind === 'selfAttention') {
          current = attention.output;
          break;
        }
        const attended = normNode(node({ kind: 'add' }, shape, current, attention.output), id + '.attentionNorm');
        let feed = denseNode(attended, id + '.feedForward.in', { units: layer.options.feedForwardWidth });
        feed = node({ kind: 'relu' }, nodes[feed].shape, feed);
        feed = denseNode(feed, id + '.feedForward.out', { units: shape[1] });
        current = normNode(node({ kind: 'add' }, shape, attended, feed), id + '.feedForwardNorm');
        break;
      }
    }
  });
  return { nodes, parameters, taps, output: current, weightCount };
}

export function seededRandom(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

export function initialWeights(graph: Graph, seed: number) {
  const random = seededRandom(seed);
  const weights = new Float32Array(graph.weightCount);
  for (const { offset, size, fanIn, fill } of graph.parameters) {
    if (fanIn) {
      const scale = Math.sqrt(3 / fanIn);
      for (let i = 0; i < size; i++) weights[offset + i] = (2 * random() - 1) * scale;
    } else if (fill !== undefined) weights.fill(fill, offset, offset + size);
  }
  return weights;
}
