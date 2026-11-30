export type Shape = readonly number[];
export type TensorBatch<T extends Shape = Shape> = {
    data: Float32Array;
    shape: readonly [number, ...T];
};
type AttentionOptions = {
    heads?: number;
    headWidth: number;
    bias?: boolean;
};
type BilinearOptions = {
    coordinates: string;
    softmax?: boolean;
    valueScale?: number;
};
type FourierOptions = {
    frequencies: number[][];
    amplitude: number;
};
type DenseOptions = {
    units: number;
    bias?: boolean;
    fanIn?: number;
    zeroWeights?: boolean;
};
type LayerNormOptions = {
    epsilon?: number;
    affine?: boolean;
    scale?: number;
};
export type Layer = ({
    kind: 'dense';
} & DenseOptions) | {
    kind: 'relu' | 'sigmoid' | 'flatten';
} | {
    kind: 'softmax';
} | ({
    kind: 'layerNorm';
    epsilon: number;
} & LayerNormOptions) | {
    kind: 'dropout';
    rate: number;
} | {
    kind: 'rayBins';
    bins: number;
} | {
    kind: 'addFrom' | 'concatFrom' | 'from';
    name: string;
} | ({
    kind: 'bilinearAttention';
} & BilinearOptions) | ({
    kind: 'fourierFeatures';
} & FourierOptions) | {
    kind: 'selfAttention';
    options: AttentionOptions;
} | {
    kind: 'transformer';
    options: AttentionOptions & {
        feedForwardWidth: number;
    };
};
export declare const dense: (options: DenseOptions) => Layer;
export declare const relu: () => Layer;
export declare const softmax: () => Layer;
export declare const fourierFeatures: (options: FourierOptions) => Layer;
export declare const sigmoid: () => Layer;
export declare const flatten: () => Layer;
export declare const layerNorm: ({ epsilon, ...options }?: LayerNormOptions) => Layer;
export declare const dropout: ({ rate }: {
    rate: number;
}) => Layer;
export declare const rayBins: ({ bins }: {
    bins: number;
}) => Layer;
export declare const from: (name: string) => Layer;
export declare const bilinearAttention: (options: BilinearOptions) => Layer;
export declare const addFrom: (name: string) => Layer;
export declare const concatFrom: (name: string) => Layer;
export declare const selfAttention: (options: AttentionOptions) => Layer;
export declare const transformer: (options: AttentionOptions & {
    feedForwardWidth: number;
}) => Layer;
type Op = {
    kind: 'input' | 'relu' | 'sigmoid' | 'flatten' | 'add' | 'concat';
} | {
    kind: 'dense';
    inputWidth: number;
    units: number;
    weights: number;
    bias: number | null;
} | {
    kind: 'layerNorm';
    width: number;
    epsilon: number;
    scale: number;
    gain: number | null;
    bias: number | null;
} | {
    kind: 'dropout';
    rate: number;
} | {
    kind: 'rayBins';
    bins: number;
} | {
    kind: 'scores' | 'mix';
    tokens: number;
    heads: number;
    headWidth: number;
    scale: number;
} | ({
    kind: 'fourierFeatures';
    bands: number;
} & FourierOptions) | {
    kind: 'softmax';
    width: number;
};
export type Node = Op & {
    inputs: number[];
    shape: Shape;
    size: number;
};
export type Parameter = {
    name: string;
    shape: Shape;
    offset: number;
    size: number;
    fanIn?: number;
    fill?: number;
};
export type Graph = {
    nodes: Node[];
    parameters: Parameter[];
    taps: Record<string, number>;
    output: number;
    weightCount: number;
};
type LayerOptions = {
    id?: string;
    save?: {
        scores?: string;
    };
};
export type Entry = {
    layer: Layer;
    options: LayerOptions;
} | {
    save: string;
};
export declare const sizeOf: (shape: Shape) => number;
export declare const shapeEquals: (a: Shape, b: Shape) => boolean;
export declare function buildGraph(inputShape: Shape, entries: Entry[]): Graph;
export declare function seededRandom(seed: number): () => number;
export declare function initialWeights(graph: Graph, seed: number): Float32Array<ArrayBuffer>;
export {};
