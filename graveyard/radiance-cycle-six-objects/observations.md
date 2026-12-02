# Radiance-cycle sequential experiment observations

> **Follow-up status:** stage pretraining followed by joint fine-tuning is completed as experiment E. Spatial/Fourier positional encoding remains a separate future option.

Three cumulative changes, run one after another. Every run starts from fresh weights; no run initializes from its predecessor. All five transitions train jointly from step 1, using the same cached six-object targets, image/field resolutions, full batch, model seed, CPU, thread count, Adam settings, and gradient clipping. The separate coordinate baseline is reused only for evaluation.

- Steps per run: **8,000**; learning rate: **2e-05**; seed: **731566**.
- Image size: 64×64; field: 32³; objects: six.
- Logging every 500 steps; checkpoint snapshots at step 1 and the final step to limit disk use. All scalar histories remain available.
- A: cycle weight **0.1**, original token configuration.
- B: retain A, change to **64 tokens × 64 features** (4 heads, 2 blocks).
- C: retain B, balance foreground/background in all three supervised image losses.
- Foreground is any ground-truth pixel differing from the known background by more than 1e-5. C gives foreground and background equal influence within each object, then averages objects. Field, embedding, and image-cycle definitions otherwise stay unchanged.
- These are cumulative, single-seed known-object fits. B changes token compression, attention computation, and parameter sharing; it is not a pure parameter-count increase. No normalization layers or functions are added.

## What the three runs establish

- **A is a modest change.** The cycle weight reduction helps the final image a little while preserving 6/6 known-description retrieval, but it does not meaningfully improve foreground or physical geometry.
- **B favors the learned last image, with costs elsewhere.** It has the best whole-image PSNR of these runs, but weaker intermediate images, embedding reconstruction, and physical foreground rendering. More internal token features did not mean more model parameters in this implementation.
- **C is useful for object visibility.** Relative to the original baseline, mean final-image foreground PSNR improves from 14.52 to 16.95 dB. It is the strongest foreground result, especially for the lamp and bench, but first-image/six-view fidelity and physical geometry remain weak.
- **None is an overall reconstruction breakthrough.** All previews still show substantial artifacts. The stripe pattern in B/C makes the current flattened row/slab token layout worth inspecting. These measurements do not establish that simply adding capacity is ineffective, because B also changed weight sharing and reduced parameter count.

The settings compare equal optimizer-update counts, not equal compute time. Each is one seed on six training objects; differences are descriptive observations, not statistical conclusions. All stages remained jointly trained throughout. The original notebook and its parameters were not edited, and its saved checkpoints were left untouched.

[A · cycle weight 0.1 stage preview](results/radiance-cycle-ablation/a-cycle-weight/preview.png) · [Metrics JSON](results/radiance-cycle-ablation/a-cycle-weight/metrics.json)

[B · add 64×64 token features stage preview](results/radiance-cycle-ablation/b-token-capacity/preview.png) · [Metrics JSON](results/radiance-cycle-ablation/b-token-capacity/metrics.json)

[C · add foreground-balanced images stage preview](results/radiance-cycle-ablation/c-foreground-images/preview.png) · [Metrics JSON](results/radiance-cycle-ablation/c-foreground-images/metrics.json)

## Results

All PSNR values are dB, higher is better. Table values are arithmetic means of the six per-object metrics, so each object has equal weight. Foreground PSNR is restricted to source-object pixels. Loss values from C are not directly comparable to earlier image losses; evaluation metrics use identical definitions for all runs.

| Run | Status | Parameters | Final image PSNR | Foreground image PSNR | Physical novel-camera PSNR | Physical foreground PSNR | Embedding cosine | Retrieval | Minutes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | complete | 1,952,760 | 18.36 | 14.52 | 16.00 | 15.81 | 0.8499 | 6/6 | — |
| A · cycle weight 0.1 | complete | 1,952,760 | 19.01 | 14.56 | 16.06 | 15.79 | 0.8697 | 6/6 | 3.9 |
| B · add 64×64 token features | complete | 836,870 | 20.25 | 15.10 | 15.86 | 14.37 | 0.7639 | 5/6 | 5.1 |
| C · add foreground-balanced images | complete | 836,870 | 19.34 | 16.95 | 15.88 | 14.54 | 0.7543 | 6/6 | 5.8 |

## Baseline

Artifacts: `output/radiance-cycle-six-objects-joint`. Tokens/width: 8/32; cycle weight: 1.0; foreground-balanced: False.

| Object | Final image PSNR | Foreground image PSNR | Physical field PSNR | Physical foreground PSNR | Embedding cosine | Retrieved description |
|---|---:|---:|---:|---:|---:|---|
| Car | 13.92 | 10.20 | 14.42 | 12.52 | 0.8702 | Car |
| Bench | 19.10 | 12.33 | 17.60 | 14.99 | 0.7648 | Bench |
| Streetlamp | 23.04 | 19.50 | 15.73 | 18.57 | 0.7893 | Streetlamp |
| Bench vise | 21.19 | 17.36 | 17.23 | 16.95 | 0.8050 | Bench vise |
| Apple | 19.22 | 16.39 | 16.44 | 16.93 | 0.9206 | Apple |
| Espresso machine | 13.68 | 11.37 | 14.59 | 14.92 | 0.9492 | Espresso machine |

Re-evaluated the saved user checkpoint with the same metric definitions as the new runs. Baseline training time was not recorded.

## A · cycle weight 0.1

Artifacts: `output/radiance-cycle-ablation/a-cycle-weight`. Tokens/width: 8/32; cycle weight: 0.1; foreground-balanced: False.

| Object | Final image PSNR | Foreground image PSNR | Physical field PSNR | Physical foreground PSNR | Embedding cosine | Retrieved description |
|---|---:|---:|---:|---:|---:|---|
| Car | 14.99 | 11.57 | 14.41 | 12.37 | 0.8880 | Car |
| Bench | 19.15 | 11.81 | 17.37 | 15.16 | 0.7910 | Bench |
| Streetlamp | 24.40 | 17.27 | 15.56 | 18.08 | 0.8168 | Streetlamp |
| Bench vise | 20.99 | 17.06 | 18.00 | 17.32 | 0.8400 | Bench vise |
| Apple | 19.24 | 16.56 | 16.49 | 16.98 | 0.9262 | Apple |
| Espresso machine | 15.27 | 13.13 | 14.53 | 14.84 | 0.9563 | Espresso machine |

Measured change from the preceding row: final image **+0.65 dB**, foreground image **+0.04 dB**, physical novel-camera render **+0.06 dB**, embedding cosine **+0.0198**.

Reducing the cycle weight gives a small final-image improvement, not a clear reconstruction breakthrough. Mean final-image PSNR rises about 0.65 dB versus baseline, while foreground PSNR rises only 0.04 dB and physical novel-camera PSNR about 0.06 dB. The lamp is a useful counterexample: full-image PSNR improves 1.36 dB but foreground PSNR drops 2.23 dB. The source-object pixels did not improve just because the mostly-background image score did. The previews remain ghosted/noisy.

## B · add 64×64 token features

Artifacts: `output/radiance-cycle-ablation/b-token-capacity`. Tokens/width: 64/64; cycle weight: 0.1; foreground-balanced: False.

| Object | Final image PSNR | Foreground image PSNR | Physical field PSNR | Physical foreground PSNR | Embedding cosine | Retrieved description |
|---|---:|---:|---:|---:|---:|---|
| Car | 15.84 | 12.76 | 14.17 | 12.06 | 0.8017 | Car |
| Bench | 19.36 | 11.35 | 17.60 | 14.30 | 0.6900 | Bench |
| Streetlamp | 27.10 | 16.65 | 18.33 | 16.74 | 0.6182 | Bench |
| Bench vise | 21.55 | 16.48 | 15.49 | 15.60 | 0.7081 | Bench vise |
| Apple | 21.21 | 19.30 | 14.42 | 13.81 | 0.8597 | Apple |
| Espresso machine | 16.46 | 14.05 | 15.18 | 13.73 | 0.9054 | Espresso machine |

Measured change from the preceding row: final image **+1.25 dB**, foreground image **+0.53 dB**, physical novel-camera render **-0.20 dB**, embedding cosine **-0.1058**.

The 64-token/64-feature representation improves mean final-image PSNR by 1.25 dB and foreground image PSNR by 0.53 dB relative to A, but physical foreground PSNR falls by about 1.42 dB and embedding cosine by 0.106. Known-description retrieval drops from 6/6 to 5/6; the streetlamp is retrieved as the bench. Clear horizontal bands appear in predicted images and diagonal bands in physical field renders. The image token chunks are entire raster rows at this configuration, so spatial tokenization is a candidate to inspect; this run alone does not prove the cause of the banding. Although internal token features increase from 256 to 4,096, parameter count falls from 1,952,760 to 836,870 because the same projections are shared across more tokens. This is a compression/weight-sharing change, not a clean test of simply adding model parameters.

## C · add foreground-balanced images

Artifacts: `output/radiance-cycle-ablation/c-foreground-images`. Tokens/width: 64/64; cycle weight: 0.1; foreground-balanced: True.

| Object | Final image PSNR | Foreground image PSNR | Physical field PSNR | Physical foreground PSNR | Embedding cosine | Retrieved description |
|---|---:|---:|---:|---:|---:|---|
| Car | 15.92 | 12.85 | 14.24 | 11.93 | 0.7742 | Car |
| Bench | 18.30 | 13.76 | 17.30 | 14.83 | 0.7057 | Bench |
| Streetlamp | 22.94 | 23.91 | 18.09 | 16.32 | 0.6323 | Streetlamp |
| Bench vise | 20.97 | 17.48 | 15.57 | 15.76 | 0.6968 | Bench vise |
| Apple | 21.30 | 19.25 | 14.69 | 14.34 | 0.8249 | Apple |
| Espresso machine | 16.58 | 14.43 | 15.39 | 14.08 | 0.8922 | Espresso machine |

Measured change from the preceding row: final image **-0.92 dB**, foreground image **+1.85 dB**, physical novel-camera render **+0.02 dB**, embedding cosine **-0.0095**.

Foreground balancing makes the intended trade-off visible: mean foreground image PSNR improves 1.85 dB over B, while full-image PSNR drops 0.92 dB. The streetlamp foreground gains 7.26 dB and the bench foreground 2.41 dB, even though their whole-image scores fall. This is the clearest evidence among the three changes that small object pixels were being neglected. Known-description retrieval returns to 6/6, but mean embedding cosine is slightly lower. Physical novel-camera PSNR changes only about +0.02 dB, and physical foreground PSNR +0.17 dB; both remain below the original baseline's physical scores. Ghosting and striping remain apparent, so this does not solve the underlying reconstruction problem.

## Visual comparison

![Learned final images](results/radiance-cycle-ablation/final-images.png)

![Physical field renders](results/radiance-cycle-ablation/physical-fields.png)


## Reproduction

```sh
PYTHONPATH=graveyard/radiance-cycle-six-objects MPLBACKEND=Agg .venv/bin/python -m radiance_cycle.ablate
```

The baseline directory and optional step/LR overrides are exposed by `--help`. The notebook and its parameters are not modified by this runner. Final modules remain independently loadable.

## D — sampled object-contrastive matching

Completed: 8,000 full-chain updates at learning rate 2e-05, fresh initialization, same seed/configuration/targets as C.

This adds one objective to C: match each predicted representation to its own target against three sampled targets from distinct other asset IDs in the current batch. Repeated views of the same asset cannot become negatives. There are 24 candidate scores per stage per six-object update; no full-dataset pair matrix is constructed.

Fixed differentiable features pool background-relative RGB and foreground-energy maps for images, and premultiplied RGB plus opacity for fields. A learned identity classifier is not used. The four stage matching losses are averaged, weighted by **0.01**, and added to existing full-resolution reconstruction losses; temperature is **0.01**. All five transitions remain jointly trained from step 1.

| Mean metric | C | D: sampled matching | Change |
|---|---:|---:|---:|
| Final image PSNR | 19.3354 | 19.3957 | +0.0603 |
| Foreground image PSNR | 16.9469 | 17.0520 | +0.1051 |
| Physical novel-camera PSNR | 15.8815 | 15.5536 | -0.3279 |
| Physical foreground PSNR | 14.5429 | 13.8221 | -0.7208 |
| Embedding cosine | 0.7543 | 0.7723 | +0.0180 |

| Object | Final image PSNR C → D | Foreground image PSNR C → D | Physical field PSNR C → D | Embedding cosine D |
|---|---:|---:|---:|---:|
| Car | 15.92 → 16.25 | 12.85 → 13.30 | 14.24 → 14.08 | 0.8022 |
| Bench | 18.30 → 18.81 | 13.76 → 13.53 | 17.30 → 16.68 | 0.6943 |
| Streetlamp | 22.94 → 22.11 | 23.91 → 24.12 | 18.09 → 17.82 | 0.6627 |
| Bench vise | 20.97 → 21.33 | 17.48 → 17.47 | 15.57 → 15.55 | 0.7229 |
| Apple | 21.30 → 21.33 | 19.25 → 19.84 | 14.69 → 14.28 | 0.8772 |
| Espresso machine | 16.58 → 16.55 | 14.43 → 14.05 | 15.39 → 14.92 | 0.8746 |

Fixed-feature nearest-target matching is a diagnostic distinct from embedding retrieval:

| Representation | C correct | D correct |
|---|---:|---:|
| text_to_image | 1/6 | 1/6 |
| image_to_multiview | 1/6 | 1/6 |
| multiview_to_field | 4/6 | 4/6 |
| field_to_image | 4/6 | 4/6 |

At this tested setting, the sampled matching objective does not resolve blurry object averages. Mean final-image PSNR changes only +0.06 dB and foreground image PSNR +0.11 dB versus C, while physical novel-camera PSNR falls 0.33 dB and physical foreground PSNR falls 0.72 dB. Every object's physical full-image score is lower. Fixed-feature nearest-target counts remain unchanged: 1/6 at the first image, 1/6 at six views, 4/6 at the field, and 4/6 at the last image. Embedding retrieval remains 6/6. A declining contrastive loss can improve scores or margins without changing those nearest-target decisions; it has not delivered sharper reconstruction here. The previews still show ghosting and strong banding. This tests one small matching weight, temperature, feature map, and negative count, not every contrastive formulation.

![C versus D image and physical-field comparison](results/radiance-cycle-object-contrastive/comparison.png)

[Raw metrics](results/radiance-cycle-object-contrastive/metrics.json) · [Run settings and matching diagnostics](results/radiance-cycle-object-contrastive/results.json)

This is one seed and one matching weight, temperature, feature map, and negative count. It does not establish whether every contrastive design helps. Different assets with identical conditioning would require additional input information or a generative latent; contrastive loss cannot resolve that ambiguity by itself.

**Follow-up completed:** see E and F below.

## Future toolbag: spatial positional encoding

Requested during the object-contrastive run; deferred so the current comparison changes only its loss. Fourier features help represent high spatial frequencies; they do not by themselves create local receptive fields or replace a coherent spatial token layout.

NeRF uses multi-frequency sine/cosine mappings of spatial coordinates to help coordinate MLPs learn high-frequency signals. A common input map includes the raw coordinate plus `sin(2^k πx)` and `cos(2^k πx)` for several frequency bands, applied separately to each axis. This is distinct from the full chain's existing learned token-index positions. The separate direct XYZ baseline already uses four bands (1, 2, 4, 8 times π), so that baseline should not be described as having no positional encoding.

Possible implementations to test later:

1. Give actual 2D image patches / 3D voxel blocks explicit coordinate features, and compare a Fourier coordinate map against learned positions while holding patch layout fixed.
2. Use a conditional coordinate decoder: `(object features, Fourier XYZ) → radiance`, with analogous `(object features, Fourier UV) → RGB` image decoders. That makes the output location an explicit decoder input and remains compatible with dense layers plus attention.

This is a future candidate, not implemented in experiment D. Spatial token layout, frequency bandwidth, and target resolution need separate controls. Encoding cannot recover details absent from the source supervision; excessively high frequencies can also be inappropriate for a coarse grid.

Primary references: [NeRF](https://arxiv.org/abs/2003.08934), [Fourier Features Let Networks Learn High Frequency Functions](https://arxiv.org/abs/2006.10739).

**Follow-up completed:** E tests pretraining with recent settings; F restores the original full recipe.

## E — stage pretraining followed by joint fine-tuning

Completed 4,000 independent teacher-input updates, then 4,000 full-chain joint updates. Total **8,000**; learning rate **2e-05**, same architecture, targets, seed, reconstruction, foreground, and contrastive settings as D. Weights and Adam state are retained across the switch.

During pretraining each stage sees its true input and learns its own target; matching losses remain per-object, while the cross-stage image-cycle term is disabled so the stage fits are independent. During fine-tuning all five stages consume predictions and train jointly, with the image-cycle term restored. This is a schedule change, not a larger update budget.

The phase-boundary model is evaluated in two ways: independently on clean teacher inputs, and as the assembled chain **before any joint update**. This distinguishes input-distribution mismatch from damage caused by subsequent fine-tuning.

| Measurement | Last image PSNR | Foreground image PSNR | Physical novel-camera PSNR | Embedding cosine | Retrieval |
|---|---:|---:|---:|---:|---:|
| D: 8,000 joint from scratch | 19.40 | 17.05 | 15.55 | 0.7723 | 6/6 |
| E: assembled after pretraining, no joint updates | 8.72 | 7.81 | 16.07 | 0.2077 | 1/6 |
| E: after joint fine-tuning | 20.64 | 18.81 | 17.34 | 0.9172 | 6/6 |

Independent stage fits at the pretraining boundary (teacher inputs):

| Object | Text→image PSNR | Image→six views PSNR | Field→image PSNR | Image→embedding cosine |
|---|---:|---:|---:|---:|
| Car | 14.10 | 19.21 | 19.03 | 0.9740 |
| Bench | 17.19 | 20.96 | 18.56 | 0.8487 |
| Streetlamp | 20.65 | 21.64 | 26.30 | 0.7331 |
| Bench vise | 20.16 | 23.04 | 23.04 | 0.8453 |
| Apple | 19.48 | 19.59 | 24.63 | 0.9178 |
| Espresso machine | 13.87 | 18.86 | 18.69 | 0.9913 |

Pretraining plus joint fine-tuning improves mean image, foreground, physical-render, and embedding metrics over matched run D. The clean-field renderer reaches 21.71 dB before fine-tuning, yet the assembled chain produces only 8.72 dB before any joint update: accumulated approximation errors and changed input distributions already matter. This does not show that composing exact stage solutions would fail. Joint fine-tuning recovers 20.64 dB, 6/6 embedding retrieval, and 17.34 dB physical novel-camera PSNR. Bench final-image PSNR falls slightly versus D; improvements are not universal, and blur/banding remain. **Standalone reuse tradeoff:** clean-field→image PSNR falls from 21.71 to 14.73 dB during joint fine-tuning. Keep pretrained stage exports for clean external inputs; final exports adapt to predicted chain inputs.

![Stage fits and assembly transition](results/radiance-cycle-pretrained/transition.png)

![Joint-only versus pretrained pipeline](results/radiance-cycle-pretrained/comparison.png)

[Raw phase measurements](results/radiance-cycle-pretrained/results.json)

This is one matched schedule at one seed. The spatial/Fourier encoding idea remains a separate future experiment; it was not added here.

## F — restore the original six-object recipe

Restore the full original recipe from fresh initialization: 8 tokens × 32 features (1,952,760 parameters), 600 independent steps at **0.002**, then restart Adam for 1,400 joint steps at **0.0002**. Joint training adds **0.5 × clean teacher-input losses** to the connected-chain losses. Cycle weight 1; foreground balancing and contrastive matching disabled. Same six objects, bit-identical cached targets, 64×64 images, 32³ field, seed 731566. The coordinate diagnostic is reused; it does not initialize the cycle.

| Run | First image PSNR | Last image PSNR | Foreground image PSNR | Physical novel-camera PSNR | Embedding cosine |
|---|---:|---:|---:|---:|---:|
| Original six-object staged run | 27.14 | 24.59 | 19.11 | 17.05 | 0.9795 |
| E: recent 4,000 + 4,000 at 2e-5 | 17.84 | 20.64 | 18.81 | 17.34 | 0.9172 |
| F: restored original recipe | 27.14 | 24.59 | 19.11 | 17.05 | 0.9795 |

| Object | Final image PSNR E → F | Physical novel-camera PSNR E → F |
|---|---:|---:|
| Car | 18.52 → 21.14 | 14.07 → 15.61 |
| Bench | 18.51 → 22.54 | 17.46 → 18.91 |
| Streetlamp | 25.06 → 29.05 | 22.06 → 16.56 |
| Bench vise | 21.59 → 23.87 | 19.21 → 17.76 |
| Apple | 22.03 → 25.97 | 16.33 → 17.22 |
| Espresso machine | 18.12 → 24.95 | 14.94 → 16.23 |

Maximum absolute weight difference versus the original saved six-object model: **0**. Standalone clean-input reuse also recovers: mean clean-field→image PSNR is **27.68 dB** (E: 14.73 dB after fine-tuning), and clean-image→embedding cosine is **0.9795**. Connected embedding retrieval is 6/6. This restores several settings together and cannot attribute the difference specifically to LR, architecture, optimizer reset, or teacher-input regularization. The original three-object result (33.73 dB) has fewer objects and remains a separate comparison.

![Recent versus restored recipe](results/radiance-cycle-restored/comparison.png)

![Original versus reproduction](results/radiance-cycle-restored/reproduction.png)

[Raw results](results/radiance-cycle-restored/results.json)

Reproduce with `PYTHONPATH=graveyard/radiance-cycle-six-objects MPLBACKEND=Agg .venv/bin/python -m radiance_cycle.restore_experiment` using a fresh output folder. Standalone clean-input and connected-chain measurements remain distinct. Spatial/Fourier encoding remains deferred.

## G — physical render supervision

Retain F's original recipe and add one physical-render objective: **weight 1.0**, foreground/background balanced within each object. Render the predicted field through the differentiable trilinear volume renderer and compare to the exact matching mesh cube-face target. Use full **64×64** targets and **64 ray samples**. One camera per update, cycling deterministically through `-X, +X, -Y, +Y, -Z, +Z`; this covers all six without storing six render graphs per update. The independent phase covers each camera 100 times; the 1,400 joint updates cover each 233 or 234 times.

Voxel supervision remains unchanged. The render term is active during independent field-stage pretraining, through the connected predicted chain during joint training, and in the existing 0.5-weight auxiliary teacher-input pass. Existing reconstruction and cycle losses retain their F settings. No new capacity, spatial encoding, dataset change, or extra updates. All models start from the same fresh seed, with 600 steps at .002 then an Adam restart for 1,400 steps at .0002. The three novel evaluation cameras never enter training.

| Mean metric | F: original recipe | G: add physical loss | Change |
|---|---:|---:|---:|
| first_image_psnr | 27.1397 | 27.0717 | -0.0681 |
| last_image_psnr | 24.5877 | 24.6723 | +0.0845 |
| last_image_fg_psnr | 19.1093 | 19.0972 | -0.0121 |
| cycle_novel_camera_psnr | 17.0479 | 20.1593 | +3.1114 |
| cycle_foreground_psnr | 15.7756 | 17.5678 | +1.7922 |
| embedding_cosine | 0.9795 | 0.9813 | +0.0019 |

| Object | Novel physical PSNR F → G | Novel physical foreground PSNR F → G | Six-face physical PSNR F → G | Mean empty-space opacity F → G |
|---|---:|---:|---:|---:|
| Car | 15.61 → 17.00 | 12.91 → 13.59 | 15.80 → 18.42 | 0.0632 → 0.0667 |
| Bench | 18.91 → 21.29 | 16.22 → 15.70 | 18.74 → 22.62 | 0.0187 → 0.0180 |
| Streetlamp | 16.56 → 20.99 | 17.57 → 19.89 | 17.11 → 22.72 | 0.0211 → 0.0157 |
| Bench vise | 17.76 → 22.65 | 16.68 → 20.66 | 17.64 → 23.45 | 0.0277 → 0.0308 |
| Apple | 17.22 → 21.70 | 16.35 → 20.14 | 17.23 → 22.34 | 0.1110 → 0.0746 |
| Espresso machine | 16.23 → 17.33 | 14.92 → 15.42 | 15.85 → 18.97 | 0.1030 → 0.1299 |

Physical novel-camera PSNR improves for all six fitted objects, with mean 17.05→20.16 dB and mean foreground 15.78→17.57 dB. The van improves 15.61→17.00 dB (foreground 12.91→13.59), but its learned field is still visibly distorted and blurry. Its side views do not recover the target silhouette. Mean opacity in target-empty van voxels increases 0.06325→0.06668; the better image score does not establish successful fog removal. The rendered voxel target still preserves recognizable van structure, so 32³ resolution alone does not explain the learned failure. Mean learned last-image PSNR is essentially unchanged, 24.59→24.67 dB; van last-image PSNR slightly drops 21.14→21.08 dB. Independent clean-field→image mean remains 27.68 dB, and clean-image embedding cosine is 0.9805. This is a useful physical-render improvement, not a solved van reconstruction.

**Clean-input diagnostic:** feeding exact mesh six-view images directly to the field stage gives van novel-camera PSNR 16.98 dB, versus 17.00 dB through the full chain. Clean inputs do not repair the van: the field stage itself remains a fitting problem. This does not distinguish architecture limits from optimization limits.

The cube-face scores measure supervised cameras; the novel-camera scores are the stronger test of view consistency, though the same six objects are fitted. Empty-space opacity is evaluated against target-empty voxels; a lower value alone does not prove correct geometry. Mesh/field representation mismatch remains because targets include lighting and thin surfaces that a view-independent 32³ shell cannot exactly reproduce.

The van comparison includes the physically rendered target voxels as well as mesh targets and F/G predictions, separating representation error from learned-field error.

![Van: all six physical cube views](results/radiance-cycle-render-supervised/van-views.png)

![F versus G: learned images and physical fields](results/radiance-cycle-render-supervised/comparison.png)

[Settings and raw measurements](results/radiance-cycle-render-supervised/results.json)

Reproduce with `PYTHONPATH=graveyard/radiance-cycle-six-objects MPLBACKEND=Agg .venv/bin/python -m radiance_cycle.render_experiment` in a fresh output directory. This is one weight and one seed, and does not isolate foreground balancing from the new render objective. Spatial/Fourier encoding remains deferred.
