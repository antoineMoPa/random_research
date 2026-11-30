# Shader neural

A TypeScript graph builder for WebGL 2 inference and batch training. The browser ES modules are in `dist/`. Run `npm install` and `npm run build` in this directory to regenerate them from `src/`.

```ts
import { adam, dense, flatten, glNeural, mse, rayBins, transformer } from "shader-neural";

const model = glNeural({ inputShape: [6] })
  .addLayer(rayBins({ bins: 12 }))
  .addLayer(transformer({ heads: 2, headWidth: 8, feedForwardWidth: 24 }))
  .addLayer(flatten())
  .addLayer(dense({ units: 4 }))
  .compileGpu({ gl, seed: 42, batchCapacity: 64, loss: mse(), optimizer: adam() });

model.step(inputs, targets, { measureLoss: true });
const complete = model.fence();
while (!complete()) await new Promise(resolve => setTimeout(resolve, 0));
const loss = model.readLoss();
const prediction = model.predict(inputs);
model.dispose();
```

A batch is a `Float32Array` plus a shape with the batch dimension first. `compileGpu()` uses an owned WebGL 2 context with `EXT_color_buffer_float`. Its forward pass, gradients, Adam moments, and parameter updates stay on the GPU. `step()` submits a batch. Use `fence()` to bound queued work and call `readLoss()` only when metrics are needed. `predict()` reads a batch back to JavaScript. `compileRayPass()` renders four channels directly to the WebGL canvas. Its shader calls the supplied GLSL function `bool modelInput(out float inputValues[N])` for each pixel. Returning false writes transparent RGBA. Draw again with new uniform values without recompiling or transferring weights.

`selfAttention()` exposes multi-head scaled dot-product attention. `transformer()` adds two residual and LayerNorm pairs around attention and a token-wise dense–ReLU–dense feed-forward network. The caller supplies input features and any position encoding. `save()` names a tensor for `addFrom()`, `concatFrom()` or `inspect()`. An attention layer can also save its pre-softmax scores via the layer options.

Call `setLearningRate(rate)` to keep Adam’s state while changing the rate for the next batch. Dropout affects training only. `snapshot()` reads model weights without Adam state. `inspect()` reads saved activations from the current weights.

`compileVolumeSampler()` evaluates XYZ inputs into a 3D texture. Creating a volume copies the current weights on the GPU so training can continue between slice draws. Call `volume.refresh()` to copy the latest weights into the same texture before redrawing the slices, or pass a new side length to resize the existing volume texture. Dispose the volume when finished.

For inference only, `compile({ gl })` provides `apply()` for GPU tensors and optional CPU reference facilities. Use `compileCpu({ loss, optimizer, seed })` to manage worker setup and batch scheduling yourself. Its synchronous `step(batch, { learningRate, dropoutRate })` preserves Adam state across batches and can override dropout rates for that step. `predict(inputs)` evaluates a batch on the CPU with dropout disabled, and `inspect(inputs)` reads saved tensors. The CPU and WebGL models share the same snapshot format.

`from(name)` starts a branch from a saved tensor. `bilinearAttention({ coordinates })` uses saved coordinate tokens to compute scaled scores with one learned matrix, then mixes the current value tokens using row-wise softmax. It supports the same score tap as `selfAttention()`.
