export const DEFAULT_ATTENTION_HEADS = 4;
export const ATTENTION_HEADS = [1, 2, 4, 8, 16];

export const DEFAULT_ATTENTION_WIDTH = 24;
export const ATTENTION_WIDTHS = [8, 12, 24, 48];

export const HIDDEN_WIDTHS = [0, 32, 64, 128, 256, 512];
export const DEFAULT_HIDDEN_WIDTH = 64;
export const DENSE_LAYER_COUNTS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
export const DEFAULT_DENSE_LAYERS = 8;
export const ACTIVATION_NAMES = { relu: 'ReLU', sigmoid: 'Sigmoid', softmax: 'Softmax' };
export const DEFAULT_ACTIVATION = 'relu';

export const NETWORK_VARIANTS = { single: 'One attention block', chained: 'Two chained attention blocks' };
export const DEFAULT_NETWORK_VARIANT = 'single';

export const PREVIEW_SIDES = [128, 256, 512];
export const DEFAULT_PREVIEW_SIDE = 256;

export const DEFAULT_LEARNING_RATE = 0.00126;
