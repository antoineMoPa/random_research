import { createGpuSamples } from './gpu-samples.mjs?v=3';
import { logWebGLResources } from '../../../lib/webgl-context-log.mjs?v=3';
import {
  adam, addFrom, dense, flatten, glNeural, mse, relu, selfAttention, sigmoid, softmax, uploadTensor,
} from '../../../lib/shader-neural/dist/index.js?v=18';
import { createFieldPreview } from './preview.mjs?v=16';
import { createMeshRays, meshCamera, orbitCamera } from './mesh-rays.mjs?v=5';
import {
  ATTENTION_HEADS, DEFAULT_ATTENTION_HEADS, ATTENTION_WIDTHS, DEFAULT_ATTENTION_WIDTH,
  HIDDEN_WIDTHS, DEFAULT_HIDDEN_WIDTH, ACTIVATION_NAMES, DEFAULT_ACTIVATION, NETWORK_VARIANTS, DEFAULT_NETWORK_VARIANT,
} from './settings.mjs?v=4';
import { referenceSlice, samplePoints, sampleSurfacePoints } from './field.mjs?v=10';

export function createTraining(canvas, callbacks) {
  const batchSize = 64;
  const holdoutSize = 256;
  const ACTIVATIONS = { relu, sigmoid, softmax };
  let hiddenWidth = DEFAULT_HIDDEN_WIDTH;
  let activation = DEFAULT_ACTIVATION;
  let variant = DEFAULT_NETWORK_VARIANT;
  const holdout = makeBatch(holdoutSize, [3, 1], 5);
  const colorHoldout = makeBatch(holdoutSize, [3, 1], 5);
  const batchesPerCapture = 12;
  const angleRandom = seededRandom(127519);
  let validationRays;
  let referenceDepth;
  let mesh, sourceMesh;
  let model, preview, samples;
  let heldoutGpu, colorHeldoutGpu;
  const previewSide = 32;
  let volumePairs, visibleVolume, bakeTicket;
  let previewWorkPending = false;
  let initialization = 0;
  let running = false;
  let batchInFlight = false;
  let steps = 0;
  let nextCapture = 0;
  let loss = 0;
  let losses = [];
  let rate = 0.002;
  let nextPreview = 0;
  let nextReport = 0;
  let revision = 0;
  let attentionWidth = DEFAULT_ATTENTION_WIDTH;
  let attentionHeads = DEFAULT_ATTENTION_HEADS;
  let inspection = { depth: 0, activations: false, weights: false };
  let view = { yaw: 139, pitch: 20, mode: 'color', depth: 0 };
  let pausedPreview = false;
  let stopped = false;
  let recovering = false;
  let resumeAfterRestore = false;

  function makeBatch(size, inputShape, outputs) {
    return {
      inputs: { shape: [size, ...inputShape], data: new Float32Array(size * inputShape.reduce((a, b) => a * b, 1)) },
      targets: { shape: [size, outputs], data: new Float32Array(size * outputs) },
    };
  }

  function seededRandom(seed) {
    let state = seed;
    return () => {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0;
      return state / 4294967296;
    };
  }

  function createModel() {
    const graph = glNeural({ inputShape: [3, 1] }).save('coordinates')
      .addLayer(dense({ units: 8 }), { id: 'position' }).addLayer(relu()).save('position')
      .addLayer(selfAttention({ heads: attentionHeads, headWidth: attentionWidth, bias: false }), { id: 'qkv' })
      .addLayer(addFrom('position')).save('features');
    if (variant === 'chained') {
      graph.addLayer(selfAttention({ heads: attentionHeads, headWidth: attentionWidth, bias: false }), { id: 'qkv2' })
        .addLayer(addFrom('features')).save('features2');
    }
    model = graph.addLayer(flatten())
      .addLayer(dense({ units: hiddenWidth }), { id: 'hidden1' }).addLayer(ACTIVATIONS[activation]()).save('hidden1')
      .addLayer(dense({ units: 5, zeroWeights: true }), { id: 'field' }).save('output')
      .compileGpu({ gl: preview.gl, loss: mse(), optimizer: adam({ learningRate: rate }), seed: 731565, batchCapacity: holdoutSize });
    volumePairs = visibleVolume = undefined;
    reset();
  }

  function reset() {
    running = pausedPreview = batchInFlight = false;
    revision++;
    bakeTicket = visibleVolume = undefined;
    previewWorkPending = false;
    model.reset();
    steps = 0;
    loss = 0;
    losses = [];
    nextCapture = nextPreview = nextReport = 0;
    logWebGLResources(preview.gl, 'weights reset');
  }

  function publishModel(type, restored = false) {
    callbacks.onModel({ type, restored, running, variant, attentionHeads, attentionWidth, hiddenWidth, activation,
      maxTextureSize: preview.gl.getParameter(preview.gl.MAX_TEXTURE_SIZE), weightCount: model.weightCount });
    publishLayers();
  }

  function draw() {
    if (!mesh || recovering || stopped || document.hidden) return;
    const slice = view.mode === 'slice';
    if (slice && validationRays && referenceDepth !== view.depth) {
      preview.setReferenceSlice(referenceSlice(validationRays, view.depth));
      referenceDepth = view.depth;
    }
    preview.draw(view.yaw, view.pitch, view.mode, view.depth, mesh, visibleVolume);
    callbacks.onDraw(Boolean(visibleVolume));
  }

  function rebuildPreview() {
    if (!model?.stepCount || bakeTicket || recovering || stopped) return;
    if (!volumePairs) {
      // Each bake shader evaluates the network once per voxel, outside the display ray loop.
      const appearance = model.compileVolumeSampler(`
        vec4 volumePixel(float result[5]) {
          return clamp(vec4(result[1], result[2], result[3], result[4]), 0.0, 1.0);
        }
      `, { format: 'rgba16f' });
      const field = model.compileVolumeSampler(`
        vec4 volumePixel(float result[5]) { return vec4(result[0], 0.0, 0.0, 1.0); }
      `, { format: 'r16f' });
      volumePairs = Array.from({ length: 2 }, () => ({ appearance: appearance(previewSide), field: field(previewSide) }));
    }
    const back = volumePairs.find(pair => pair !== visibleVolume);
    back.appearance.refresh();
    back.field.refresh();
    const ticket = bakeTicket = { model, revision, steps: model.stepCount, slice: 0, started: performance.now() };
    function nextSlice() {
      if (bakeTicket !== ticket || model !== ticket.model || revision !== ticket.revision || recovering || stopped) return;
      if (document.hidden) { requestAnimationFrame(nextSlice); return; }
      previewWorkPending = true;
      try {
        back.appearance.drawSlice(ticket.slice);
        back.field.drawSlice(ticket.slice);
        afterGpu(() => {
          if (bakeTicket !== ticket) return;
          previewWorkPending = false;
          if (++ticket.slice < previewSide) {
            requestAnimationFrame(nextSlice);
          } else {
            visibleVolume = back;
            bakeTicket = undefined;
            nextPreview = performance.now() + Math.max(1600, performance.now() - ticket.started);
            draw();
            // A single step or pause during this bake still needs the newest weights displayed.
            if (!running && model.stepCount !== ticket.steps) rebuildPreview();
          }
        });
      } catch (error) {
        fail(error);
      }
    }
    nextSlice();
  }

  function afterGpu(callback) {
    const source = preview, sourceModel = model;
    const ready = sourceModel.fence();
    function poll() {
      if (preview !== source || model !== sourceModel || recovering || stopped) return;
      try {
        if (!ready()) requestAnimationFrame(poll);
        else callback();
      } catch (error) {
        fail(error);
      }
    }
    requestAnimationFrame(poll);
  }

  function captureTrainingView() {
    const yaw = angleRandom() * 360;
    const pitch = Math.asin(2 * angleRandom() - 1) * 180 / Math.PI;
    samples.capture(orbitCamera(yaw, pitch));
  }

  function trainBatch(measureLoss) {
    const { inputs, targets } = samples.sample(72 + model.stepCount);
    model.step(inputs, targets, { measureLoss });
  }

  function publishLayers() {
    if (!model || (!inspection.activations && !inspection.weights)) return;
    const activations = inspection.activations
      ? model.inspect({ shape: [1, 3, 1], data: Float32Array.of(0, 0, inspection.depth) }) : undefined;
    const weights = inspection.weights ? model.snapshot().parameters : undefined;
    callbacks.onLayers({ activations, weights, depth: inspection.depth });
  }

  function publish() {
    const distanceMetrics = model.measure(heldoutGpu.inputs, heldoutGpu.targets);
    const colorMetrics = model.measure(colorHeldoutGpu.inputs, colorHeldoutGpu.targets);
    const estimate = distanceMetrics.read();
    const colors = colorMetrics.read();
    distanceMetrics.dispose();
    colorMetrics.dispose();
    callbacks.onProgress({
      steps, loss, history: losses, mae: estimate[0],
      colorMae: (colors[1] + colors[2] + colors[3]) / 3, alphaMae: colors[4],
    });
    losses = [];
    publishLayers();
  }

  function run({ single = false } = {}) {
    if (!model || stopped || recovering || batchInFlight || (!running && !single)) return;
    if (previewWorkPending || document.hidden) {
      const currentModel = model, currentRevision = revision;
      requestAnimationFrame(() => {
        if (model === currentModel && revision === currentRevision) run({ single });
      });
      return;
    }
    batchInFlight = true;
    const activeRevision = revision;
    if (model.stepCount >= nextCapture) {
      captureTrainingView();
      nextCapture = model.stepCount + batchesPerCapture;
    }
    const measureLoss = single || performance.now() >= nextReport;
    trainBatch(measureLoss);
    afterGpu(() => {
      if (revision !== activeRevision) return;
      batchInFlight = false;
      steps = model.stepCount;
      if (measureLoss) {
        const currentLoss = model.readLoss();
        if (!Number.isFinite(currentLoss)) throw new Error('WebGL training produced a non-finite loss.');
        loss = steps === 1 ? currentLoss : loss * 0.92 + currentLoss * 0.08;
        losses.push({ batch: steps, value: loss });
      }
      const now = performance.now();
      if (measureLoss || !running) {
        publish();
        nextReport = now + 800;
      }
      if (single || pausedPreview || now >= nextPreview) rebuildPreview();
      pausedPreview = false;
      // Leave time for input and painting before submitting the next batch.
      if (running) requestAnimationFrame(() => run());
    });
  }

  function fail(error) {
    if (preview?.gl.isContextLost()) {
      suspendContext();
      return;
    }
    stopped = true;
    running = false;
    callbacks.onError(error);
  }

  function suspendContext() {
    if (recovering) return;
    recovering = true;
    resumeAfterRestore = running;
    running = false;
    previewWorkPending = false;
    bakeTicket = undefined;
    initialization++;
    revision++;
    callbacks.onContextLost();
  }

  const yieldToBrowser = () => new Promise(resolve => requestAnimationFrame(() => setTimeout(resolve, 0)));

  async function initializeScene(restored = false) {
    const ticket = ++initialization;
    const scenePreview = preview;
    const current = () => ticket === initialization && scenePreview === preview && !recovering && !stopped;
    mesh = createMeshRays(preview.gl, sourceMesh);
    draw();
    callbacks.onStage?.('Capturing reference views…');
    await yieldToBrowser();
    if (!current()) return;
    if (!validationRays) {
      const heldOutViews = 8;
      const captures = [];
      for (let i = 0; i < heldOutViews; i++) {
        const capture = mesh.capture(meshCamera(i, heldOutViews));
        if (capture.hits.length) captures.push(capture);
        await yieldToBrowser();
        if (!current()) return;
      }
      if (!captures.length) throw new Error('The mesh renderer did not return held-out ray hits.');
      samplePoints(holdout, captures, seededRandom(5159));
      sampleSurfacePoints(colorHoldout, captures, seededRandom(6701));
      validationRays = captures;
    }
    // CPU copies are retained only for the displayed reference slice. Training captures stay on GPU.
    heldoutGpu = { inputs: uploadTensor(preview.gl, holdout.inputs), targets: uploadTensor(preview.gl, holdout.targets) };
    colorHeldoutGpu = { inputs: uploadTensor(preview.gl, colorHoldout.inputs), targets: uploadTensor(preview.gl, colorHoldout.targets) };
    samples = createGpuSamples(preview.gl, mesh, batchSize);
    for (let i = 0; i < 8; i++) captureTrainingView();
    referenceDepth = undefined;
    callbacks.onStage?.('Preparing training shaders…');
    await yieldToBrowser();
    if (!current()) return;
    createModel();
    draw();
    running = restored && resumeAfterRestore;
    resumeAfterRestore = false;
    publishModel('ready', restored);
    if (running) requestAnimationFrame(() => run());
  }

  function releaseScene() {
    bakeTicket = visibleVolume = volumePairs = undefined;
    previewWorkPending = false;
    initialization++;
    model?.dispose();
    model = undefined;
    samples?.dispose();
    for (const batch of [heldoutGpu, colorHeldoutGpu]) {
      batch?.inputs.dispose();
      batch?.targets.dispose();
    }
    heldoutGpu = colorHeldoutGpu = undefined;
    mesh?.dispose();
    mesh = undefined;
    preview?.dispose();
  }

  async function restoreContext(canvas) {
    try {
      releaseScene();
      preview = createFieldPreview(canvas);
      recovering = false;
      if (!sourceMesh) return;
      await initializeScene(true);
    } catch (error) {
      fail(error);
    }
  }

  // Keep asynchronous GPU completion checks, while exposing ordinary calls to the UI.
  function safely(action) {
    return (...args) => {
      if (stopped || recovering) return;
      try {
        const result = action(...args);
        return result instanceof Promise ? result.catch(fail) : result;
      } catch (error) {
        fail(error);
      }
    };
  }

  preview = createFieldPreview(canvas);
  const onContextLost = event => { event.preventDefault(); suspendContext(); };
  const onContextRestored = () => restoreContext(canvas);
  canvas.addEventListener('webglcontextlost', onContextLost);
  canvas.addEventListener('webglcontextrestored', onContextRestored);
  const onVisibilityChange = () => {
    if (stopped) return;
    callbacks.onVisibilityChange?.(document.hidden);
    if (!document.hidden) {
      try {
        draw();
        if (!running && pausedPreview && !batchInFlight && model) {
          publish();
          rebuildPreview();
          pausedPreview = false;
        }
      } catch (error) { fail(error); }
    }
  };
  document.addEventListener('visibilitychange', onVisibilityChange);

  return {
    setMesh(meshData) {
      sourceMesh = meshData;
      safely(initializeScene)();
    },
    setView(nextView) {
      view = nextView;
      if (!stopped && !recovering) {
        try { draw(); } catch (error) { fail(error); }
      }
    },
    play: safely(() => {
      running = true;
      run();
    }),
    pause: safely(() => {
      running = false;
      pausedPreview = true;
      if (steps && !batchInFlight && !document.hidden) {
        publish();
        rebuildPreview();
        pausedPreview = false;
      }
    }),
    step: safely(() => run({ single: true })),
    reset: safely(() => {
      reset();
      draw();
      callbacks.onModel({ type: 'reset' });
      publishLayers();
    }),
    setArchitecture: safely(async settings => {
      const nextVariant = settings.variant ?? variant;
      const nextHeads = settings.attentionHeads ?? attentionHeads;
      if (!ATTENTION_HEADS.includes(nextHeads) || !Object.hasOwn(NETWORK_VARIANTS, nextVariant) || !ATTENTION_WIDTHS.includes(settings.attentionWidth) || !HIDDEN_WIDTHS.includes(settings.hiddenWidth)
        || !Object.hasOwn(ACTIVATION_NAMES, settings.activation)) throw new Error('Unsupported network settings.');
      revision++;
      variant = nextVariant;
      attentionHeads = nextHeads;
      attentionWidth = settings.attentionWidth;
      hiddenWidth = settings.hiddenWidth;
      activation = settings.activation;
      bakeTicket = undefined;
      previewWorkPending = false;
      model.dispose();
      model = undefined;
      visibleVolume = volumePairs = undefined;
      draw();
      await yieldToBrowser();
      if (stopped || recovering) return;
      createModel();
      draw();
      publishModel('architecture');
    }),
    setLearningRate(value) {
      rate = value;
      if (stopped || recovering) return;
      model?.setLearningRate(rate);
    },
    dispose() {
      stopped = true;
      running = false;
      revision++;
      canvas.removeEventListener('webglcontextlost', onContextLost);
      canvas.removeEventListener('webglcontextrestored', onContextRestored);
      document.removeEventListener('visibilitychange', onVisibilityChange);
      releaseScene();
    },
    inspect: safely(settings => {
      inspection = settings;
      publishLayers();
    }),
  };
}
