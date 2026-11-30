import { trackWebGLContext } from '../../../lib/webgl-context-log.mjs?v=3';
import {
  adam, addFrom, bilinearAttention, dense, dropout, flatten, fourierFeatures, from, glNeural,
  layerNorm, rayBins, relu, rgbaLoss, selfAttention, sigmoid, softmax,
} from '../../../lib/shader-neural/dist/index.js?v=13';
import {
  ACTIVATION, BINS, CHAINED_ATTENTION_VARIANT, FOURIER_AMPLITUDE, FOURIER_DIRECTION_BANDS,
  FOURIER_POSITION_BANDS, TRANSFORMER_ATTENTION_VARIANT, VARIANTS, attentionShape,
} from './network.mjs?v=11';
import { COMPONENTS, FRAME_RADIUS, RAYS_PER_BATCH, RAY_ENCODING } from './rays.mjs?v=10';
import { createRgbaReadback, displayRgba } from './readback.mjs?v=3';

const seed = 731565;
const slots = COMPONENTS.length;
const scoreCount = slots ** 2;
const scoreTap = { id: 'attention', save: { scores: 'scores' } };
const comparisonVariants = new Set([CHAINED_ATTENTION_VARIANT, TRANSFORMER_ATTENTION_VARIANT]);
export const isAttentionComparison = variant => comparisonVariants.has(variant);

const activations = { [ACTIVATION.SIGMOID]: sigmoid, [ACTIVATION.RELU]: relu, [ACTIVATION.SOFTMAX]: softmax };

function attentionGraph(id, hiddenSize, attentionSize) {
  const variant = VARIANTS[id];
  const { count } = attentionShape(variant, attentionSize);
  const model = glNeural({ inputShape: [slots] }).save('ray');

  if (variant.fourier) {
    const frequencies = COMPONENTS.map((_, i) => i < 3 ? FOURIER_POSITION_BANDS : FOURIER_DIRECTION_BANDS);
    model.addLayer(fourierFeatures({ frequencies, amplitude: FOURIER_AMPLITUDE })).save('fourierFeatures')
      .addLayer(from('ray'));
  }
  if (count && !variant.projectedAttention) {
    model.addLayer(rayBins({ bins: attentionSize })).save('coordinates').addLayer(from('ray'));
  }

  model.addLayer(rayBins({ bins: BINS })).save('encoded');
  if (variant.projectedAttention) {
    model.addLayer(selfAttention({ headWidth: attentionSize, bias: false }), scoreTap).addLayer(addFrom('encoded'));
  } else if (count) {
    for (let head = 0; head < count; head++) {
      const options = {
        coordinates: 'coordinates', softmax: Boolean(variant.scaledAttention),
        valueScale: variant.scaledAttention ? 1 : 1 / (slots * count),
      };
      model.addLayer(from('encoded'))
        .addLayer(bilinearAttention(options), { id: 'attention-' + head, save: { scores: 'scores' + head } })
        .save('mix' + head);
    }
    for (let head = count - 2; head >= 0; head--) model.addLayer(addFrom('mix' + head));
    model.addLayer(addFrom('encoded'));
  }

  const skipInput = variant.fourier ? 'fourierFeatures' : 'encoded';
  model.addLayer(layerNorm({ affine: false, scale: 1 / Math.sqrt(BINS) })).save('features')
    .addLayer(flatten())
    .addLayer(dense({ units: hiddenSize, fanIn: slots }), { id: 'hidden' });
  if (!variant.inputSkipToSecond) {
    model.save('featuresPath').addLayer(from(skipInput)).addLayer(flatten())
      .addLayer(dense({ units: hiddenSize, bias: false, zeroWeights: true }), { id: 'rawSkip' })
      .addLayer(addFrom('featuresPath'));
  }
  if (count) {
    model.save('attentionInput').addLayer(from(variant.projectedAttention ? 'scores' : 'scores0')).addLayer(flatten());
    for (let head = 1; head < count; head++) model.addLayer(concatFrom('scores' + head));
    model.addLayer(dense({ units: hiddenSize, bias: false, fanIn: count * scoreCount }), { id: 'scoreSkip' })
      .addLayer(addFrom('attentionInput'));
  }
  if (variant.raySkip) {
    model.save('rayPath').addLayer(from('ray'))
      .addLayer(dense({ units: hiddenSize, bias: false }), { id: 'hiddenRay' }).addLayer(addFrom('rayPath'));
  }

  const activateHidden = activations[variant.activation];
  model.addLayer(activateHidden()).save('hiddenValues').addLayer(dropout({ rate: 0 }));
  if (variant.secondHidden) {
    model.addLayer(dense({ units: hiddenSize, fanIn: hiddenSize / 2 }), { id: 'second' });
    if (variant.inputSkipToSecond || variant.fourier) {
      model.save('secondPath').addLayer(from(skipInput)).addLayer(flatten())
        .addLayer(dense({ units: hiddenSize, bias: false, zeroWeights: true }), {
          id: variant.inputSkipToSecond ? 'rawSkip' : 'secondSkip',
        })
        .addLayer(addFrom('secondPath'));
    }
    model.addLayer(activateHidden()).save('secondValues').addLayer(dropout({ rate: 0 }));
  }
  return model.addLayer(dense({ units: 4 }), { id: 'output' }).save('logits').addLayer(sigmoid()).save('rgba');
}

export function createAttentionTrainer(gl, variant, hiddenSize, attentionSize, batchCapacity) {
  return attentionGraph(variant, hiddenSize, attentionSize)
    .compileGpu({ gl, seed, loss: rgbaLoss(), optimizer: adam(), batchCapacity });
}

const weightLabels = {
  'attention.attention.query.weights': 'query',
  'attention.attention.key.weights': 'key',
  'attention.attention.value.weights': 'value',
  'attention.attention.output.weights': 'attentionOutput',
  'hidden.weights': 'hidden',
  'hidden.bias': 'hiddenBias',
  'scoreSkip.weights': 'scoreSkip',
  'second.weights': 'secondDense',
  'second.bias': 'secondBias',
  'rawSkip.weights': 'rawSkip',
  'hiddenRay.weights': 'hiddenRay',
  'secondSkip.weights': 'secondSkip',
  'output.weights': 'output',
  'output.bias': 'outputBias',
};

function rayInput(rayEncoding) {
  const position = rayEncoding === RAY_ENCODING.SPHERE_ENTRY
    ? 'offset.x * cameraRight + offset.y * cameraUp - sqrt(depthSquared) * rayDirection' : 'vec3(offset, 0.0)';
  const direction = rayEncoding === RAY_ENCODING.IMAGE_PLANE ? 'vec3(0.0)' : 'rayDirection';
  return `
    bool modelInput(out float ray[${slots}]) {
      vec2 offset = (gl_FragCoord.xy * (2.0 / gridSize) - 1.0) * ${FRAME_RADIUS};
      float depthSquared = 1.0 - dot(offset, offset);
      if (depthSquared < 0.0) return false;
      vec3 pos = ${position};
      vec3 dir = ${direction};
      ray[0] = pos.x;
      ray[1] = pos.y;
      ray[2] = pos.z;
      ray[3] = dir.x;
      ray[4] = dir.y;
      ray[5] = dir.z;
      return true;
    }
  `;
}

function inspectionWeights(parameters, count, size) {
  const weights = {};
  for (const { name, data } of parameters) {
    const mapped = weightLabels[name];
    if (mapped) weights[mapped] = data;
  }
  const matrices = parameters.filter(({ name }) => name.endsWith('.matrix.weights'));
  if (matrices.length) {
    weights.attention = new Float32Array(count * size * size);
    matrices.forEach(({ data }, index) => weights.attention.set(data, index * size * size));
  }
  return weights;
}

function compilePreview(model, rayEncoding) {
  return model.compileRayPass({ inputGLSL: rayInput(rayEncoding), uniforms: {
    gridSize: 'float', rayDirection: 'vec3', cameraRight: 'vec3', cameraUp: 'vec3',
  } });
}

function inspectPreview(model, id, attentionSize) {
  const variant = VARIANTS[id];
  const taps = ['features', 'hiddenValues', 'logits', 'rgba'];
  if (variant.fourier) taps.push('fourierFeatures');
  if (variant.secondHidden) taps.push('secondValues');
  return {
    snapshot: () => inspectionWeights(model.snapshot().parameters, attentionShape(variant).count, attentionSize),
    inspectActivations(ray) {
      const values = model.inspect({ shape: [1, slots], data: Float32Array.from(ray) }, { taps });
      return Object.fromEntries(Object.entries(values).map(([name, { data }]) => [name, data]));
    },
  };
}

export function createSharedAttentionPreview(gl, canvas, id, hiddenSize, attentionSize, rayEncoding, maxSide) {
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) throw new Error('Could not create the prediction display.');
  const model = createAttentionTrainer(gl, id, hiddenSize, attentionSize, RAYS_PER_BATCH);
  const framebuffer = gl.createFramebuffer();
  const texture = gl.createTexture();
  let side = 0;
  let pass, readback;
  try {
    if (!framebuffer) throw new Error('Could not create the prediction framebuffer.');
    if (!texture) throw new Error('Could not allocate the prediction texture.');
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, maxSide, maxSide);
    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      throw new Error('The prediction framebuffer is incomplete.');
    }
    pass = compilePreview(model, rayEncoding);
    readback = createRgbaReadback(gl, maxSide);
  } catch (error) {
    gl.deleteTexture(texture);
    gl.deleteFramebuffer(framebuffer);
    model.dispose();
    throw error;
  } finally {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  return {
    weightCount: model.weightCount,
    model,
    inspection: inspectPreview(model, id, attentionSize),
    draw({ direction, right, up }, size, tile) {
      side = size;
      pass.draw({ gridSize: size, rayDirection: direction, cameraRight: right, cameraUp: up }, {
        target: { framebuffer, width: size, height: size },
        scissor: tile,
      });
    },
    queueRead() {
      gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
      try {
        gl.readBuffer(gl.COLOR_ATTACHMENT0);
        readback.queue(side);
      } finally {
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      }
    },
    fence: () => model.fence(),
    present() {
      const pixels = readback.read(side);
      displayRgba(context, pixels, side);
      return pixels;
    },
    dispose() {
      model.dispose();
      gl.deleteTexture(texture);
      gl.deleteFramebuffer(framebuffer);
      readback.dispose();
    },
  };
}

export function createAttentionPreview(canvas, id, hiddenSize, attentionSize, rayEncoding = RAY_ENCODING.VIEW_PLANE) {
  const gl = trackWebGLContext(canvas.getContext('webgl2', {
    alpha: true, premultipliedAlpha: false, antialias: false, depth: false, preserveDrawingBuffer: true,
  }), `Neural LOD preview (${canvas.id || 'canvas'})`);
  if (!gl) throw new Error('WebGL 2 is required for the neural preview.');
  const model = attentionGraph(id, hiddenSize, attentionSize).compile({ gl, seed });
  try {
    const pass = compilePreview(model, rayEncoding);
    const initialWeights = model.snapshot();
    const fences = new Set();
    return {
      weightCount: model.weightCount,
      upload: model.loadWeights,
      reset: () => model.loadWeights(initialWeights),
      draw({ direction, right, up }, size) {
        if (canvas.width !== size) canvas.width = canvas.height = size;
        pass.draw({ gridSize: size, rayDirection: direction, cameraRight: right, cameraUp: up });
      },
      fence() {
        const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        if (!sync) throw new Error('Could not fence the preview render.');
        fences.add(sync);
        gl.flush();
        return () => {
          if (!fences.has(sync)) return true;
          const result = gl.clientWaitSync(sync, gl.SYNC_FLUSH_COMMANDS_BIT, 0);
          if (result === gl.TIMEOUT_EXPIRED) return false;
          gl.deleteSync(sync);
          fences.delete(sync);
          if (result === gl.WAIT_FAILED) throw new Error('The preview render failed.');
          return true;
        };
      },
      readPixels() {
        const pixels = new Uint8Array(canvas.width * canvas.height * 4);
        gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
        return pixels;
      },
      inspection: inspectPreview(model, id, attentionSize),
      dispose() {
        for (const sync of fences) gl.deleteSync(sync);
        fences.clear();
        model.dispose();
      },
    };
  } catch (error) {
    model.dispose();
    throw error;
  }
}
