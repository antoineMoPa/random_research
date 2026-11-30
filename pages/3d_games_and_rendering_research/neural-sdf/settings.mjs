export const DEFAULT_ATTENTION_HEADS = 1;
export const ATTENTION_HEADS = [1, 2, 4, 8, 16];

export const DEFAULT_ATTENTION_WIDTH = 8;
export const ATTENTION_WIDTHS = [DEFAULT_ATTENTION_WIDTH, 12, 24, 48];

export const HIDDEN_WIDTHS = [32, 64, 128, 256, 512];
export const DEFAULT_HIDDEN_WIDTH = 64;
export const ACTIVATION_NAMES = { relu: 'ReLU', sigmoid: 'Sigmoid', softmax: 'Softmax' };
export const DEFAULT_ACTIVATION = 'relu';

export const NETWORK_VARIANTS = { single: 'Single attention', chained: 'Two chained attentions' };
export const DEFAULT_NETWORK_VARIANT = 'single';
