import { createGpuSamples } from './gpu-samples.mjs?v=1';
import { logWebGLResources } from '../../../lib/webgl-context-log.mjs?v=3';
import {
  adam, addFrom, dense, flatten, glNeural, mse, relu, selfAttention, sigmoid, softmax, uploadTensor,
} from '../../../lib/shader-neural/dist/index.js?v=16';
import { createFieldPreview } from './preview.mjs?v=15';
import { createMeshRays, meshCamera, orbitCamera } from './mesh-rays.mjs?v=4';
import {
  ATTENTION_WIDTHS, DEFAULT_ATTENTION_WIDTH, HIDDEN_WIDTHS, DEFAULT_HIDDEN_WIDTH, ACTIVATION_NAMES, DEFAULT_ACTIVATION,
} from './settings.mjs?v=2';
import { referenceSlice, samplePoints, sampleSurfacePoints } from './field.mjs?v=9';

export function createTraining(canvas, callbacks) {
  const batchSize = 64;
  const holdoutSize = 256;
  const ACTIVATIONS = { relu, sigmoid, softmax };
  let hiddenWidth = DEFAULT_HIDDEN_WIDTH;
  let activation = DEFAULT_ACTIVATION;
  const holdout = makeBatch(holdoutSize, [3, 1], 5);
  const colorHoldout = makeBatch(holdoutSize, [3, 1], 5);
  const batchesPerCapture = 12;
  const angleRandom = seededRandom(127519);
  let validationRays;
  let referenceDepth;
  let mesh, sourceMesh;
  let model, preview, samples;
  let heldoutGpu, colorHeldoutGpu;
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
  let inspection = { depth: 0, activations: false, weights: false };
  let view = { yaw: 139, pitch: 20, mode: 'color', depth: 0 };
  let pausedPreview = false;
  let stopped = false;
  let framePending = false;
  let viewDirty = false;
  let recovering = false;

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
    model = glNeural({ inputShape: [3, 1] }).save('coordinates')
      .addLayer(dense({ units: 8 }), { id: 'position' }).addLayer(relu()).save('position')
      .addLayer(selfAttention({ heads: 1, headWidth: attentionWidth, bias: false }), { id: 'qkv' })
      .addLayer(addFrom('position')).save('features')
      .addLayer(flatten())
      .addLayer(dense({ units: hiddenWidth }), { id: 'hidden1' }).addLayer(ACTIVATIONS[activation]()).save('hidden1')
      .addLayer(dense({ units: 5, zeroWeights: true }), { id: 'field' }).save('output')
      .compileGpu({ gl: preview.gl, loss: mse(), optimizer: adam({ learningRate: rate }), seed: 731565, batchCapacity: holdoutSize });
    const evaluator = model.evaluator('surface');
    preview.setEvaluator(evaluator);
    reset();
  }

  function reset() {
    running = pausedPreview = batchInFlight = false;
    revision++;
    model.reset();
    steps = 0;
    loss = 0;
    losses = [];
    nextCapture = nextPreview = nextReport = 0;
    logWebGLResources(preview.gl, 'weights reset');
  }

  function publishModel(type, restored = false) {
    callbacks.onModel({ type, restored, attentionWidth, hiddenWidth, activation, weightCount: model.weightCount });
    publishLayers();
  }

  function draw() {
    viewDirty = true;
    if (!model || framePending || recovering) return;
    framePending = true;
    viewDirty = false;
    const activeRevision = revision;
    const slice = view.mode === 'slice';
    const learned = model.stepCount > 0;
    const weights = learned ? model.evaluatorWeights() : undefined;
    const started = performance.now();
    if (slice && referenceDepth !== view.depth) {
      preview.setReferenceSlice(referenceSlice(validationRays, view.depth));
      referenceDepth = view.depth;
    }
    preview.draw(view.yaw, view.pitch, view.mode, view.depth, mesh, weights);
    afterGpu(() => {
      if (activeRevision !== revision) {
        framePending = false;
        draw();
        return;
      }
      nextPreview = performance.now() + Math.max(1600, performance.now() - started);
      framePending = false;
      callbacks.onDraw(learned);
      if (viewDirty) draw();
    });
  }

  function afterGpu(callback) {
    const source = preview;
    const ready = model.fence();
    function poll() {
      if (preview !== source || recovering || stopped) return;
      try {
        if (!ready()) setTimeout(poll, 0);
        else callback();
      } catch (error) {
        fail(error);
      }
    }
    setTimeout(poll, 0);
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
    if (!model || batchInFlight || (!running && !single)) return;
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
      if (single || pausedPreview || (!framePending && now >= nextPreview)) draw();
      pausedPreview = false;
      // Leave time for input and painting before submitting the next batch.
      if (running) setTimeout(run, 16);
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
    running = false;
    framePending = false;
    revision++;
    callbacks.onContextLost();
  }

  function initializeScene(restored = false) {
    mesh = createMeshRays(preview.gl, sourceMesh);
    if (!validationRays) {
      const heldOutViews = 8;
      const captures = Array.from({ length: heldOutViews }, (_, i) => mesh.capture(meshCamera(i, heldOutViews)))
        .filter(capture => capture.hits.length);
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
    createModel();
    draw();
    publishModel('ready', restored);
  }

  function restoreContext(canvas) {
    try {
      model?.dispose();
      samples?.dispose();
      for (const batch of [heldoutGpu, colorHeldoutGpu]) {
        batch?.inputs.dispose();
        batch?.targets.dispose();
      }
      preview = createFieldPreview(canvas);
      recovering = false;
      if (!sourceMesh) return;
      initializeScene(true);
    } catch (error) {
      fail(error);
    }
  }

  // Keep asynchronous GPU completion checks, while exposing ordinary calls to the UI.
  function safely(action) {
    return (...args) => {
      if (stopped || recovering) return;
      try {
        return action(...args);
      } catch (error) {
        fail(error);
      }
    };
  }

  preview = createFieldPreview(canvas);
  canvas.addEventListener('webglcontextlost', event => {
    event.preventDefault();
    suspendContext();
  });
  canvas.addEventListener('webglcontextrestored', () => restoreContext(canvas));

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
      pausedPreview = batchInFlight;
      if (steps && !batchInFlight) {
        publish();
        draw();
      }
    }),
    step: safely(() => run({ single: true })),
    reset: safely(() => {
      reset();
      draw();
      callbacks.onModel({ type: 'reset' });
      publishLayers();
    }),
    setArchitecture: safely(settings => {
      if (!ATTENTION_WIDTHS.includes(settings.attentionWidth) || !HIDDEN_WIDTHS.includes(settings.hiddenWidth)
        || !Object.hasOwn(ACTIVATION_NAMES, settings.activation)) throw new Error('Unsupported network settings.');
      attentionWidth = settings.attentionWidth;
      hiddenWidth = settings.hiddenWidth;
      activation = settings.activation;
      model.dispose();
      createModel();
      draw();
      publishModel('architecture');
    }),
    setLearningRate(value) {
      rate = value;
      if (stopped || recovering) return;
      model?.setLearningRate(rate);
    },
    inspect: safely(settings => {
      inspection = settings;
      publishLayers();
    }),
  };
}
