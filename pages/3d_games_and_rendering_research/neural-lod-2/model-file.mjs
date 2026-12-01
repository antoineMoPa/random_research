import {
  ATTENTION_HEADS, ATTENTION_WIDTHS, HIDDEN_WIDTHS, DENSE_LAYER_COUNTS,
  ACTIVATION_NAMES, NETWORK_VARIANTS,
} from './settings.mjs?v=7';

export const MODEL_FILE_FORMAT = 'neural-lod-2';
export const MODEL_FILE_VERSION = 1;
export const MAX_MODEL_FILE_BYTES = 80 * 1024 * 1024;

export function readModelFile(text) {
  const file = JSON.parse(text);
  if (file?.format !== MODEL_FILE_FORMAT || file.version !== MODEL_FILE_VERSION) {
    throw new Error('Choose a Neural LOD 2 weights file exported by this page (version 1).');
  }
  const settings = file.architecture;
  if (!settings || typeof settings.assetId !== 'string' || !Object.hasOwn(NETWORK_VARIANTS, settings.variant)
      || !ATTENTION_HEADS.includes(settings.attentionHeads) || !ATTENTION_WIDTHS.includes(settings.attentionWidth)
      || !HIDDEN_WIDTHS.includes(settings.hiddenWidth) || !DENSE_LAYER_COUNTS.includes(settings.denseLayers)
      || !Object.hasOwn(ACTIVATION_NAMES, settings.activation)) {
    throw new Error('The weights file has unsupported network settings.');
  }
  if (!Array.isArray(file.parameters) || !file.parameters.length) throw new Error('The weights file has no parameters.');
  const names = new Set();
  const parameters = file.parameters.map(parameter => {
    if (!parameter || typeof parameter.name !== 'string' || names.has(parameter.name)
        || !Array.isArray(parameter.shape) || !parameter.shape.length
        || !parameter.shape.every(value => Number.isSafeInteger(value) && value > 0)
        || !Array.isArray(parameter.data) || parameter.data.length !== parameter.shape.reduce((a, b) => a * b, 1)
        || !parameter.data.every(value => typeof value === 'number' && Number.isFinite(value))) {
      throw new Error('The weights file contains invalid or duplicate parameters.');
    }
    names.add(parameter.name);
    const data = Float32Array.from(parameter.data);
    if (!data.every(Number.isFinite)) throw new Error('The weights exceed the FP32 range.');
    return { name: parameter.name, shape: parameter.shape, data };
  });
  return { architecture: settings, parameters };
}

export function writeModelFile(architecture, snapshot) {
  return JSON.stringify({
    format: MODEL_FILE_FORMAT, version: MODEL_FILE_VERSION, architecture,
    parameters: snapshot.parameters.map(({ name, shape, data }) => {
      if (!data.every(Number.isFinite)) throw new Error('Cannot export non-finite weights. Reset the model and train again.');
      return { name, shape, data: Array.from(data) };
    }),
  });
}
