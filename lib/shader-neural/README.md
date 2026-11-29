# Shader neural

A small TypeScript graph builder for WebGL 2 inference and batch training in a CPU worker. The static demos load the checked-in browser ES modules from `dist/`. Run `npm install` and `npm run build` in this directory to regenerate them from `src/`.

```ts
import { adam, dense, flatten, glNeural, mse, rayBins, transformer } from "shader-neural";

const model = glNeural({ inputShape: [6] })
  .addLayer(rayBins({ bins: 12 }))
  .addLayer(transformer({ heads: 2, headWidth: 8, feedForwardWidth: 24 }))
  .addLayer(flatten())
  .addLayer(dense({ units: 4 }))
  .compile({ gl, seed: 42 });

const trainer = model.createTrainer({ loss: mse(), optimizer: adam() });
await trainer.step({ inputs, targets });
const prediction = model.apply(inputs);
const pixels = prediction.read();

prediction.dispose();
trainer.dispose();
model.dispose();
```

A batch is a `Float32Array` plus a shape with the batch dimension first. `apply()` returns a GPU tensor and requires `EXT_color_buffer_float`. `compileRayPass()` renders four channels directly to the WebGL canvas. Its shader calls the supplied GLSL function `bool modelInput(out float inputValues[N])` for each pixel. Returning false writes transparent RGBA. Draw with new uniform values to orbit without recompiling or transferring weights.

`selfAttention()` exposes multi-head scaled dot-product attention. `transformer()` adds two residual and LayerNorm pairs around attention and a token-wise dense–ReLU–dense feed-forward network. The caller supplies input features and any position encoding. `save()` names a tensor for `addFrom()`, `concatFrom()` or `inspect()`. An attention layer can also save its pre-softmax scores via the layer options.

Use one trainer per model and await each `step()` before submitting the next. The worker applies Adam and publishes updated weights as part of the step. Call `trainer.setLearningRate(rate)` to update the rate for the next submitted batch while keeping Adam’s state. Dropout affects training only. `snapshot()` stores weights without optimizer state. Dispose the trainer before calling `loadWeights()` to replace them. `inspect()` evaluates named tensors against the current weights with the JavaScript reference.

The Neural LOD Transformer block demo in `pages/3d_games_and_rendering_research/neural-lod/shader-neural-demo.html` uses this package for both training and inference.
