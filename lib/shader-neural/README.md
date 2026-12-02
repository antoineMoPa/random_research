# Shader neural

A TypeScript graph builder for WebGL 2 inference and batch training. The browser ES modules are in `dist/`. Use npm 9 or newer and run `npm ci --ignore-scripts` and `npm run build` in this directory to regenerate them from `src/`.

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
// Keep inference on GPU. Read only when JavaScript actually needs the data.
const prediction = model.apply(inputs);
// anotherShader samples prediction.texture; or anotherModel.apply(prediction)
prediction.dispose();
model.dispose();
```

A batch is a `Float32Array` plus a shape with the batch dimension first. `compileGpu()` uses the supplied WebGL 2 context with `EXT_color_buffer_float`. Its forward pass, gradients, Adam moments, and parameter updates stay on the GPU. `step()` submits a batch. Use `fence()` to bound queued work and call `readLoss()` only when metrics are needed. `apply()` returns an owned GPU tensor without reading it back. `predict()` explicitly reads a batch back to JavaScript. `compileRayPass()` renders four channels directly to the WebGL canvas. Its shader calls the supplied GLSL function `bool modelInput(out float inputValues[N])` for each pixel. Returning false writes transparent RGBA. Draw again with new uniform values without recompiling or transferring weights.

`selfAttention()` exposes multi-head scaled dot-product attention. `transformer()` adds two residual and LayerNorm pairs around attention and a token-wise dense–ReLU–dense feed-forward network. The caller supplies input features and any position encoding. `save()` names a tensor for `addFrom()`, `concatFrom()` or `inspect()`. An attention layer can also save its pre-softmax scores via the layer options.

Call `setLearningRate(rate)` to keep Adam’s state while changing the rate for the next batch. Dropout affects training only. `snapshot()` reads model weights without Adam state. `inspect()` reads saved activations from the current weights.

`compileVolumeSampler()` evaluates XYZ inputs into a 3D texture. The default format is RGBA8; use `{ format: 'r16f' }` for a signed scalar field or `{ format: 'rgba16f' }` for floating-point RGBA. Creating a volume copies the current weights on the GPU so training can continue between slice draws. Call `volume.refresh()` to copy the latest weights into the same texture before redrawing the slices, or pass a new side length to resize the existing volume texture. Dispose the volume when finished.

Both `compileGpu()` and inference-only `compile({ gl })` accept CPU batches or same-context GPU tensors in `apply()`. GPU tensors expose `gl`, `texture`, `width`, `height`, and `shape`, plus explicit `read()` and `dispose()`. Textures use RGBA32F: each batch item occupies a row; texel `x` stores features `4*x` through `4*x+3`, with zero padding in the last texel. GPU inputs may have a larger row stride (`width`) than their feature count requires. Sample a feature with `texelFetch(tensorTexture, ivec2(feature / 4, batchItem), 0)[feature % 4]`.

An `apply()` result is an independent snapshot; subsequent inference or training does not overwrite it. The caller disposes it; model disposal also releases its remaining results. Inputs are borrowed for command submission and must belong to the same WebGL context. For a persistent CPU dataset, `uploadTensor(gl, batch)` uploads once and returns a caller-owned GPU tensor. GPU inputs are validated for shape, dimensions, and context; their values are not downloaded for CPU validation.

`compileGpu().step(inputs, targets)` also accepts GPU tensors for either argument: it unpacks them into the training textures with GPU passes. No tensor readback or CPU upload is needed for GPU inputs. `model.measure(inputs, targets)` reduces mean absolute error on the GPU and returns a GPU tensor of shape `[1, ...outputShape]`. Its explicit `.read()` transfers only the reduced per-channel values, instead of the full prediction batch. `step()` does not measure or read loss unless requested; `readLoss()`, `drainLosses()`, `predict()`, `snapshot()`, and `inspect()` are explicit readback APIs. `fence()` polls GPU completion without transferring tensor data. Its ten-second active-polling timeout excludes hidden-document time and scheduling gaps longer than 250 ms between polls, so browser suspension is not treated as a GPU hang. Hidden-document polls do not submit GPU wait commands; dispose the model to release abandoned fences.

For inference only, `compile({ gl })` provides `apply()` for GPU tensors and optional CPU reference facilities. Use `compileCpu({ loss, optimizer, seed })` to manage worker setup and batch scheduling yourself. Its synchronous `step(batch, { learningRate, dropoutRate })` preserves Adam state across batches and can override dropout rates for that step. `predict(inputs)` evaluates a batch on the CPU with dropout disabled, and `inspect(inputs)` reads saved tensors. The CPU and WebGL models share the same snapshot format.

`from(name)` starts a branch from a saved tensor. `bilinearAttention({ coordinates })` uses saved coordinate tokens to compute scaled scores with one learned matrix, then mixes the current value tokens using row-wise softmax. It supports the same score tap as `selfAttention()`.

Browser regression checks: serve the repository and open `lib/shader-neural/tests/gpu-residency.html`. They check GPU-only inference chaining and training, numeric parity, result lifetime, scalar reductions, and validation.
