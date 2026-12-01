# Neural LOD 2

Open `../neural-lod-2.html` through the repository’s HTTP server.

This experiment copies the Neural SDF architecture and UI patterns into a separate ray-appearance study. Its page, controls, diagnostics, settings, rendering, sampling, model-file handling, and training controller live here. It shares the shader-neural library and existing vendor/model assets; it does not import implementation modules from the SDF or original LOD experiment.

The network maps five continuous tokens (image-plane U/V and camera direction XYZ) to RGBA. Each token projects to eight learned features, followed by residual Q/K/V attention, learned LayerNorm, optional chained attention, zero or more dense hidden layers, and a sigmoid RGBA output. Training runs directly on the main thread, yields between GPU batches, and suspends in hidden tabs.

Training samples a rolling pool of 24 random camera renders, replacing one view every 12 batches. Eight fixed camera renders supply held-out ray metrics. Training and held-out captures use 64 × 64 rasters. Both views always use the selected render resolution, including during training: 256 × 256 by default, with 128 × 128 and 512 × 512 also available. Training loss reuses the batch forward pass and is sampled about every 800 ms. Held-out inference runs every five seconds during continuous training and for each single batch; its readback waits for GPU completion. Layer inspectors refresh while paused. Held-out MAE describes sampled rays; silhouette IoU and premultiplied RGBA PSNR describe the current preview.

JSON exports include the architecture, asset ID, and exact FP32 weights. Import validates a candidate model before replacing active weights and starts a fresh Adam optimizer and batch count. Select the matching asset before importing. The library's `loadWeights` API is required.

For the browser regression suite, open `tests/lifecycle.html`. It checks training, input/output dimensions, diagnostics, reset, exact weight and inference round trips, rejected-import preservation, chained multi-head attention without hidden layers, and WebGL context recovery. It reports PASS or FAIL on the page.
