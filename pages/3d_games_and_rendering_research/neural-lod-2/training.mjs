import {
  adam, addFrom, dense, flatten, glNeural, layerNorm, mse, relu, selfAttention, sigmoid, softmax, uploadTensor,
} from '../../../lib/shader-neural/dist/index.js?v=19';
import { createMeshRenderer } from './mesh.mjs';
import { createPreview } from './preview.mjs';
import { createSamples, HOLDOUT_SIZE, rayValues } from './samples.mjs';
import { orbitView } from './rays.mjs?v=10';
import {
  ATTENTION_HEADS, ATTENTION_WIDTHS, HIDDEN_WIDTHS, DENSE_LAYER_COUNTS, ACTIVATION_NAMES, NETWORK_VARIANTS,
  DEFAULT_ATTENTION_HEADS, DEFAULT_ATTENTION_WIDTH, DEFAULT_HIDDEN_WIDTH, DEFAULT_DENSE_LAYERS,
  DEFAULT_ACTIVATION, DEFAULT_NETWORK_VARIANT, DEFAULT_LEARNING_RATE, PREVIEW_SIDES, DEFAULT_PREVIEW_SIDE,
} from './settings.mjs?v=7';

const ACTIVATIONS = { relu, sigmoid, softmax };
const yieldFrame = () => new Promise(resolve => requestAnimationFrame(resolve));

export function createTraining(canvas, callbacks) {
  const renderer = createMeshRenderer('Neural LOD 2 source mesh');
  const preview = createPreview(canvas, renderer);
  const gl = preview.gl;
  let settings = { variant: DEFAULT_NETWORK_VARIANT, attentionHeads: DEFAULT_ATTENTION_HEADS,
    attentionWidth: DEFAULT_ATTENTION_WIDTH, hiddenWidth: DEFAULT_HIDDEN_WIDTH,
    denseLayers: DEFAULT_DENSE_LAYERS, activation: DEFAULT_ACTIVATION };
  let model, heldout, sourceAsset, loaded = false, imported = false, running = false, busy = false, stopped = false;
  let revision = 0, rate = DEFAULT_LEARNING_RATE, loss = 0, lastReport = 0, lastPreview = 0, previewBatch;
  let validation, lastValidation = 0;
  let side = DEFAULT_PREVIEW_SIDE;
  let inspection = { activations: false, weights: false };
  let view = { yaw: 139, pitch: 24, size: 512, auto: false };
  let recovering = false, resumeAfterRestore = false;
  let samples;

  function validate(next) {
    if (!Object.hasOwn(NETWORK_VARIANTS, next.variant) || !ATTENTION_HEADS.includes(next.attentionHeads)
      || !ATTENTION_WIDTHS.includes(next.attentionWidth) || !HIDDEN_WIDTHS.includes(next.hiddenWidth)
      || !DENSE_LAYER_COUNTS.includes(next.denseLayers) || !Object.hasOwn(ACTIVATION_NAMES, next.activation)) {
      throw new Error('Unsupported network settings.');
    }
    if (5 * next.attentionHeads * next.attentionWidth > gl.getParameter(gl.MAX_TEXTURE_SIZE)) {
      throw new Error('Attention size exceeds this device’s WebGL texture capacity.');
    }
  }

  function compile(next = settings) {
    validate(next);
    const graph = glNeural({ inputShape: [5, 1] }).save('coordinates')
      .addLayer(dense({ units: 8 }), { id: 'position' }).addLayer(relu()).save('position')
      .addLayer(selfAttention({ heads: next.attentionHeads, headWidth: next.attentionWidth, bias: false }), { id: 'qkv' })
      .addLayer(addFrom('position')).save('features')
      .addLayer(layerNorm(), { id: 'norm1' }).save('normalizedFeatures');
    if (next.variant === 'chained') graph
      .addLayer(selfAttention({ heads: next.attentionHeads, headWidth: next.attentionWidth, bias: false }), { id: 'qkv2' })
      .addLayer(addFrom('normalizedFeatures')).save('features2')
      .addLayer(layerNorm(), { id: 'norm2' }).save('normalizedFeatures2');
    graph.addLayer(flatten());
    if (next.hiddenWidth) for (let i = 1; i <= next.denseLayers; i++) {
      const id = 'hidden' + i;
      graph.addLayer(dense({ units: next.hiddenWidth }), { id }).addLayer(ACTIVATIONS[next.activation]()).save(id);
    }
    return graph.addLayer(dense({ units: 4 }), { id: 'field' }).addLayer(sigmoid()).save('output')
      .compileGpu({ gl, loss: mse(), optimizer: adam({ learningRate: rate }), seed: 731565, batchCapacity: HOLDOUT_SIZE });
  }

  function fail(error) {
    if (stopped || recovering) return;
    stopped = true;
    running = false;
    callbacks.onError(error);
  }
  function safely(action) {
    return (...args) => {
      if (stopped || recovering) return;
      try {
        const result = action(...args);
        return result instanceof Promise ? result.catch(fail) : result;
      } catch (error) { fail(error); }
    };
  }
  function layers() {
    if (!model || running || document.hidden) return;
    callbacks.onLayers({ activations: inspection.activations ? model.inspect({ shape: [1, 5, 1],
      data: rayValues(orbitView(view.yaw, view.pitch)) }) : undefined,
    weights: inspection.weights ? model.snapshot().parameters : undefined });
  }
  function publishModel(type, restored = false) {
    callbacks.onModel({ ...settings, type, restored, running, sourceBytes: sourceAsset.bytes,
      weightCount: model.weightCount, maxTextureSize: gl.getParameter(gl.MAX_TEXTURE_SIZE) });
    layers();
  }
  function draw() {
    if (!loaded || stopped || recovering || document.hidden) return;
    const learned = Boolean(model?.stepCount || imported);
    const useMesh = view.auto && view.size >= 48;
    const metrics = preview.draw(model, learned, view, side, useMesh);
    previewBatch = model?.stepCount ?? 0;
    callbacks.onDraw(learned || useMesh);
    callbacks.onPreview({ side: learned && !useMesh ? side : undefined, batch: previewBatch, useMesh, ...metrics });
    lastPreview = performance.now();
  }
  function report() {
    callbacks.onProgress({ steps: model.stepCount, loss, ...validation,
      history: [{ batch: model.stepCount, value: loss }] });
    layers();
    lastReport = performance.now();
  }
  function clearState() {
    revision++;
    busy = running = imported = false;
    loss = undefined;
    validation = undefined;
    lastReport = lastPreview = lastValidation = 0;
    preview.invalidate();
  }
  async function run(single = false) {
    if (!model || busy || stopped || recovering || (!running && !single)) return;
    busy = true;
    const ticket = revision;
    let metric;
    try {
      // A hidden tab retains its requested step and resumes without submitting GPU work.
      while (document.hidden) {
        await yieldFrame();
        if (revision !== ticket || stopped || recovering) return;
      }
      if (model.stepCount % 12 === 0) samples.captureRandom();
      const measureLoss = single || loss === undefined || performance.now() - lastReport > 800;
      const batch = samples.batch();
      model.step(batch.inputs, batch.targets, { measureLoss });
      // Reuse the training forward pass for loss. Run the larger validation forward pass separately.
      if (single || (measureLoss && (!validation || performance.now() - lastValidation >= 5000))) {
        metric = model.measure(heldout.inputs, heldout.targets);
      }
      const complete = model.fence();
      do {
        await yieldFrame();
        if (revision !== ticket || stopped || recovering) return;
      } while (!complete());
      busy = false;
      if (measureLoss) {
        const current = model.readLoss();
        if (!Number.isFinite(current)) throw new Error('Training produced a non-finite loss.');
        loss = loss === undefined ? current : .92 * loss + .08 * current;
      }
      if (metric) {
        // Both training loss and validation are complete before either readback.
        const errors = metric.read();
        metric.dispose(); metric = undefined;
        validation = { mae: errors.reduce((a, b) => a + b, 0) / 4,
          colorMae: (errors[0] + errors[1] + errors[2]) / 3, alphaMae: errors[3], validationSteps: model.stepCount };
        lastValidation = performance.now();
      }
      if (measureLoss || !running) report();
      if (single || !running || performance.now() - lastPreview > 1000) draw();
      if (running) requestAnimationFrame(() => safely(run)());
    } catch (error) { busy = false; fail(error); }
    finally {
      // Disposal/reset owns pending results after a revision change; context loss releases its handles.
      if (metric && ticket === revision && !gl.isContextLost()) metric.dispose();
    }
  }

  async function loadAsset(asset, restored = false) {
    clearState();
    loaded = false;
    const ticket = revision;
    const current = () => ticket === revision && !stopped && !recovering;
    callbacks.onStage('Loading mesh…');
    const source = await renderer.load(asset);
    if (!current()) return;
    renderer.activate(source.model);
    sourceAsset = { ...asset, bytes: source.bytes };
    if (!restored) view = { ...view, yaw: asset.view[0], pitch: asset.view[1] };
    heldout?.inputs.dispose(); heldout?.targets.dispose();
    samples = createSamples(renderer);
    callbacks.onStage('Capturing held-out and initial training views…');
    const captures = [];
    for (let i = 0; i < 8; i++) {
      captures.push(samples.captureHoldout(i));
      samples.captureRandom();
      await yieldFrame();
      if (!current()) return;
    }
    const batch = samples.holdout(captures);
    heldout = { inputs: uploadTensor(gl, batch.inputs), targets: uploadTensor(gl, batch.targets) };
    callbacks.onStage('Preparing training shaders…');
    await yieldFrame();
    if (!current()) return;
    model?.dispose();
    model = compile();
    loaded = true;
    running = restored && resumeAfterRestore;
    resumeAfterRestore = false;
    publishModel('ready', restored);
    draw();
    if (running) safely(run)();
  }
  function contextLost(event) {
    event.preventDefault();
    if (recovering) return;
    resumeAfterRestore = running;
    recovering = true;
    running = busy = false;
    revision++;
    // Context loss releases its GPU objects. Forget those handles before restoration.
    if (!gl.isContextLost()) {
      model?.dispose(); heldout?.inputs.dispose(); heldout?.targets.dispose();
    }
    model = heldout = undefined;
    preview.invalidate();
    callbacks.onContextLost();
  }
  async function restore() {
    if (gl.isContextLost() || renderer.gl.isContextLost() || stopped) return;
    recovering = false;
    preview.invalidate();
    try {
      renderer.refreshEnvironment();
      if (sourceAsset) await loadAsset(sourceAsset, true);
    } catch (error) { fail(error); }
  }
  for (const target of [preview.canvas, renderer.canvas]) {
    target.addEventListener('webglcontextlost', contextLost);
    target.addEventListener('webglcontextrestored', restore);
  }
  const visibility = () => {
    callbacks.onVisibilityChange?.(document.hidden);
    if (!document.hidden) safely(draw)();
  };
  document.addEventListener('visibilitychange', visibility);

  return {
    setAsset: safely(loadAsset),
    setView: safely(next => { view = next; draw(); if (!running) layers(); }),
    play: safely(() => { running = true; run(); }),
    pause: safely(() => { running = false; if (!busy) { draw(); layers(); } }),
    step: safely(() => run(true)),
    reset: safely(() => { clearState(); model.reset(); publishModel('reset'); draw(); }),
    setArchitecture: safely(async next => {
      validate(next);
      clearState();
      settings = { variant: next.variant, attentionHeads: next.attentionHeads, attentionWidth: next.attentionWidth,
        hiddenWidth: next.hiddenWidth, denseLayers: next.denseLayers, activation: next.activation };
      model.dispose(); model = undefined;
      draw();
      await yieldFrame();
      if (stopped || recovering) return;
      model = compile();
      publishModel('architecture'); draw();
    }),
    setLearningRate(value) { rate = value; if (!stopped && !recovering) model?.setLearningRate(rate); },
    setPreviewSettings: safely(next => {
      if (!PREVIEW_SIDES.includes(next.side)) throw new Error('Unsupported preview settings.');
      side = next.side;
      draw();
    }),
    inspect: safely(next => { inspection = next; layers(); }),
    exportWeights() {
      if (!model || stopped || recovering) throw new Error('The model is not ready.');
      return { architecture: { ...settings, assetId: sourceAsset.id }, snapshot: model.snapshot() };
    },
    importWeights(file) {
      if (!model || stopped || recovering || running || busy) throw new Error('Pause training before importing weights.');
      if (file.architecture.assetId !== sourceAsset.id) throw new Error('Select the asset used by this weights file before importing.');
      const candidate = compile(file.architecture);
      try { candidate.loadWeights(file); } catch (error) { candidate.dispose(); throw error; }
      clearState();
      model.dispose(); model = candidate;
      const next = file.architecture;
      settings = { variant: next.variant, attentionHeads: next.attentionHeads, attentionWidth: next.attentionWidth,
        hiddenWidth: next.hiddenWidth, denseLayers: next.denseLayers, activation: next.activation };
      imported = true;
      publishModel('import'); draw();
    },
    dispose() {
      stopped = true; running = false; revision++;
      document.removeEventListener('visibilitychange', visibility);
      for (const target of [preview.canvas, renderer.canvas]) {
        target.removeEventListener('webglcontextlost', contextLost);
        target.removeEventListener('webglcontextrestored', restore);
      }
      model?.dispose(); heldout?.inputs.dispose(); heldout?.targets.dispose();
      renderer.dispose();
    },
  };
}
