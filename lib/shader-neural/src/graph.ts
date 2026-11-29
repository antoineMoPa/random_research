export type Shape = readonly number[];
export type TensorBatch<T extends Shape = Shape> = {
  data: Float32Array;
  shape: readonly [number, ...T];
};

type AttentionOptions = { heads?: number; headWidth: number };
export type Layer =
  | { kind: 'dense'; units: number }
  | { kind: 'relu' | 'sigmoid' | 'flatten' }
  | { kind: 'layerNorm'; epsilon: number }
  | { kind: 'dropout'; rate: number }
  | { kind: 'rayBins'; bins: number }
  | { kind: 'addFrom' | 'concatFrom'; name: string }
  | { kind: 'selfAttention'; options: AttentionOptions }
  | { kind: 'transformer'; options: AttentionOptions & { feedForwardWidth: number } };

export const dense = ({ units }: { units: number }): Layer => ({ kind: 'dense', units });
export const relu = (): Layer => ({ kind: 'relu' });
export const sigmoid = (): Layer => ({ kind: 'sigmoid' });
export const flatten = (): Layer => ({ kind: 'flatten' });
export const layerNorm = ({ epsilon = 1e-5 } = {}): Layer => ({ kind: 'layerNorm', epsilon });
export const dropout = ({ rate }: { rate: number }): Layer => ({ kind: 'dropout', rate });
export const rayBins = ({ bins }: { bins: number }): Layer => ({ kind: 'rayBins', bins });
export const addFrom = (name: string): Layer => ({ kind: 'addFrom', name });
export const concatFrom = (name: string): Layer => ({ kind: 'concatFrom', name });
export const selfAttention = (options: AttentionOptions): Layer => ({ kind: 'selfAttention', options });
export const transformer = (options: AttentionOptions & { feedForwardWidth: number }): Layer => ({ kind: 'transformer', options });

type Op =
  | { kind: 'input' | 'relu' | 'sigmoid' | 'flatten' | 'add' | 'concat' }
  | { kind: 'dense'; inputWidth: number; units: number; weights: number; bias: number }
  | { kind: 'layerNorm'; width: number; epsilon: number; gain: number; bias: number }
  | { kind: 'dropout'; rate: number }
  | { kind: 'rayBins'; bins: number }
  | { kind: 'scores' | 'mix'; tokens: number; heads: number; headWidth: number }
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

  function denseNode(input: number, units: number, id: string) {
    dimension(units, 'Dense units');
    const shape = nodes[input].shape;
    const inputWidth = shape[shape.length - 1];
    return node({
      kind: 'dense', inputWidth, units,
      weights: parameter(id + '.weights', [units, inputWidth], { fanIn: inputWidth }),
      bias: parameter(id + '.bias', [units]),
    }, [...shape.slice(0, -1), units], input);
  }

  function normNode(input: number, epsilon: number, id: string) {
    if (!Number.isFinite(epsilon) || epsilon <= 0) throw new Error('LayerNorm epsilon must be positive');
    const shape = nodes[input].shape;
    const width = shape[shape.length - 1];
    return node({
      kind: 'layerNorm', width, epsilon,
      gain: parameter(id + '.gain', [width], { fill: 1 }), bias: parameter(id + '.bias', [width]),
    }, shape, input);
  }

  function attentionNode(input: number, { heads = 1, headWidth }: AttentionOptions, id: string) {
    const shape = nodes[input].shape;
    if (shape.length !== 2) throw new Error('Attention expects [tokens, features]');
    const [tokens, features] = shape;
    const width = dimension(heads, 'Attention heads') * dimension(headWidth, 'Attention head width');
    const q = denseNode(input, width, id + '.query');
    const k = denseNode(input, width, id + '.key');
    const v = denseNode(input, width, id + '.value');
    const scores = node({ kind: 'scores', heads, headWidth, tokens }, [heads, tokens, tokens], q, k);
    const probabilities = node({ kind: 'softmax', width: tokens }, [heads, tokens, tokens], scores);
    const mixed = node({ kind: 'mix', heads, headWidth, tokens }, [tokens, width], probabilities, v);
    return { output: denseNode(mixed, features, id + '.output'), scores };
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
    if (options.save?.scores && layer.kind !== 'selfAttention' && layer.kind !== 'transformer') {
      throw new Error('Only attention layers expose scores');
    }
    const { shape, size } = nodes[current];
    switch (layer.kind) {
      case 'dense':
        current = denseNode(current, layer.units, id);
        break;
      case 'layerNorm':
        current = normNode(current, layer.epsilon, id);
        break;
      case 'dropout':
        if (!Number.isFinite(layer.rate) || layer.rate < 0 || layer.rate >= 1) throw new Error('Dropout rate must be in [0, 1)');
        current = node(layer, shape, current);
        break;
      case 'rayBins':
        if (shape.length !== 1) throw new Error('rayBins expects a vector');
        current = node(layer, [size, dimension(layer.bins, 'Ray bins', 2)], current);
        break;
      case 'flatten':
        current = node(layer, [size], current);
        break;
      case 'relu':
      case 'sigmoid':
        current = node(layer, shape, current);
        break;
      case 'addFrom':
      case 'concatFrom': {
        const saved = taps[layer.name];
        if (!Object.hasOwn(taps, layer.name)) throw new Error('Unknown saved tensor ' + layer.name);
        if (layer.kind === 'addFrom') {
          if (!shapeEquals(shape, nodes[saved].shape)) throw new Error('Residual shapes must match');
          current = node({ kind: 'add' }, shape, current, saved);
        } else {
          if (shape.length !== 1) throw new Error('Concatenate into a vector using flatten() first');
          current = node({ kind: 'concat' }, [size + nodes[saved].size], current, saved);
        }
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
        const attended = normNode(node({ kind: 'add' }, shape, current, attention.output), 1e-5, id + '.attentionNorm');
        let feed = denseNode(attended, layer.options.feedForwardWidth, id + '.feedForward.in');
        feed = node({ kind: 'relu' }, nodes[feed].shape, feed);
        feed = denseNode(feed, shape[1], id + '.feedForward.out');
        current = normNode(node({ kind: 'add' }, shape, attended, feed), 1e-5, id + '.feedForwardNorm');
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
