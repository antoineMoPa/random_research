# Radiance cycle v2: post-joint continuation

Notebook: [neural-radiance-cycle-v2.ipynb](neural-radiance-cycle-v2.ipynb). Saved HTML: [v2 results](../pages/notebooks/neural-radiance-cycle-v2.html).

Copied the restored three-object baseline and continued `joint-01400` for another 1,400 updates. Adam moments and LR 0.0002 were retained. Losses, 0.5 teacher-input supervision, seeds, architecture, target data, and evaluation cameras were unchanged. The original notebook and `output/radiance-cycle/` tensors were preserved. V2 tensors and machine-readable comparisons live locally under `output/radiance-cycle-v2/`; results and plots are embedded in the notebook for review without tensors.

| Object | Learned last-image PSNR (Higher is better), before → after | Physical novel-camera foreground PSNR (Higher is better), before → after |
|---|---:|---:|
| Car | 33.27 → 35.57 dB (Higher is better) | 13.73 → 13.79 dB (Higher is better) |
| Bench | 33.82 → 33.36 dB (Higher is better) | 17.75 → 17.85 dB (Higher is better) |
| Streetlamp | 34.11 → 34.20 dB (Higher is better) | 18.11 → 18.20 dB (Higher is better) |

All embedding reconstruction MSEs improved. Independent field→text cosine improved from 0.99819 → 0.99901 (car), 0.98213 → 0.98556 (bench), and 0.98118 → 0.99219 (streetlamp). The physically rendered predicted fields remain blurred and mottled. Extra optimization offers only small physical-field gains and mixed learned-image gains; this single continuation does not resolve the 3D representation bottleneck or establish generalization.

Verification: full notebook execution from a fresh kernel; six unit tests pass. The continuation regression compares resumed and uninterrupted Adam updates with exactly equal weights, verifies stage exports and optimizer step counts, and checks source preservation and incompatible-checkpoint rejection.


## Four-object extension in the same notebook

Same architecture, same initialization seed and update schedule, with one extra apple. The three-object targets were checked against the expanded dataset before training.

| Object | Learned final-image PSNR (Higher is better): 3 → 4 objects | Physical novel-camera foreground PSNR (Higher is better): 3 → 4 objects |
|---|---:|---:|
| Car | 35.57 → 35.56 dB (Higher is better) | 13.79 → 12.81 dB (Higher is better) |
| Bench | 33.36 → 34.24 dB (Higher is better) | 17.85 → 17.61 dB (Higher is better) |
| Streetlamp | 34.20 → 34.03 dB (Higher is better) | 18.20 → 18.73 dB (Higher is better) |

Apple: **32.99 dB (Higher is better)** learned final-image PSNR (Higher is better), **16.99 dB (Higher is better)** physical novel-camera foreground PSNR (Higher is better), and **0.99994** embedding cosine.

These are one-seed fitting results for the known training objects. The physically rendered field and learned image decoder must be assessed separately; a convincing learned image does not establish accurate geometry.

Optional asset: pinned NVIDIA SimReady apple, with authored material colors and CC BY 4.0 attribution in `radiance_cycle/assets.json`. Run `PYTHONPATH=notebooks .venv/bin/python -m radiance_cycle.fetch_assets` to retrieve it. Artifacts are isolated under `output/radiance-cycle-v2-four-objects/`. The three-object sections remain in this notebook above the four-object extension. Four-object cycle training starts from scratch; 600 independent, 1,400 joint, and 1,400 post-joint updates. The direct comparator is refit for 2,400 steps. The extra post-joint phase retains Adam moments and LR 0.0002. Nine tests pass; full notebook execution validates both experiments.

Adding the apple leaves the learned final images broadly comparable: car −0.01 dB (Higher is better), bench +0.88 dB (Higher is better), and streetlamp −0.18 dB (Higher is better). Physical novel-camera foreground PSNR (Higher is better) changes by −0.98, −0.24, and +0.53 dB (Higher is better), respectively. The apple is recognizable through the learned image decoder, but its physically rendered field remains noisy. For the apple, the extra post-joint phase improves learned-image PSNR (Higher is better) from 30.32 to 32.99 dB (Higher is better) while physical foreground PSNR (Higher is better) declines from 17.39 to 16.99 dB (Higher is better); the image/geometry gap persists.


## 11. Longer-schedule result

The current settings increased by 25%: **2,400/1,400/1,400/1,400 → 3,000/1,750/1,750/1,750** (coordinate-field comparator / each-stage pretraining / full-chain fine-tuning / extra full-chain). The saved previous four-object run used **2,400/600/1,400/1,400**, so the reference comparison also includes the earlier change in pretraining duration. Both runs use the same four-object targets, architecture, initialization seeds, losses, and learning-rate policy.

| Object | Learned final-image PSNR (Higher is better): previous → longer | Physical novel-camera foreground PSNR (Higher is better): previous → longer |
|---|---:|---:|
| Car | 35.56 → 41.22 dB (Higher is better) | 12.81 → 12.83 dB (Higher is better) |
| Bench | 34.24 → 39.88 dB (Higher is better) | 17.61 → 17.58 dB (Higher is better) |
| Streetlamp | 34.03 → 37.78 dB (Higher is better) | 18.73 → 18.79 dB (Higher is better) |
| Apple | 32.99 → 39.63 dB (Higher is better) | 16.99 → 17.99 dB (Higher is better) |

Mean per-object change: **+5.42 dB (Higher is better)** learned final-image PSNR (Higher is better) and **+0.26 dB (Higher is better)** physical novel-camera foreground PSNR (Higher is better). These are arithmetic averages of per-object dB (Higher is better) values, not pooled-pixel PSNR (Higher is better). See the previews and individual rows for regressions. This single-seed fit does not establish generalization or isolate the effect of each phase. The physical renderer remains the geometry check; the learned decoder can produce good images from noisy fields.

Model details: [Markdown](neural-radiance-cycle-v2-model-details.md), [JSON](neural-radiance-cycle-v2-model-details.json). Ten tests pass, including a check that architecture inspection preserves the next seeded model initialization. The full v2 notebook was re-executed from a fresh kernel, with the prior completed schedules retained. New artifacts are isolated under `output/radiance-cycle-v2-four-objects-steps-3000-1750-1750-1750`.

All four learned final-image scores improve in this run. The apple accounts for most of the physical-field gain (+1.00 dB (Higher is better) foreground PSNR (Higher is better)); car +0.02 dB (Higher is better), bench −0.03 dB (Higher is better), and streetlamp +0.06 dB (Higher is better) are nearly unchanged. The cleaner learned images therefore do not indicate that the noisy physical-field bottleneck has been resolved.


## 14. Wider-model result

Width 32 → 48 increases the chain by **52.4%** and combined trainable models by **51.6%**. The four targets, GELU, losses, optimizer policy, and 3,000/1,750/1,750/1,750 update schedule are held fixed. The comparison is one seeded fit per width; it does not establish variability across seeds.

| Object | Learned final-image PSNR (Higher is better), dB (Higher is better): width 32 → 48 | Physical novel-camera foreground PSNR (Higher is better), dB (Higher is better): width 32 → 48 |
|---|---:|---:|
| Car | 41.22 → 42.64 | 12.83 → 13.67 |
| Bench | 39.88 → 40.22 | 17.58 → 17.94 |
| Streetlamp | 37.78 → 40.47 | 18.79 → 18.69 |
| Apple | 39.63 → 43.34 | 17.99 → 18.48 |

Residual first-difference RMS **(Lower is better)**, in RGB [0,1] units:

| Object | Text→image background (Lower is better): width 32 → 48 | Learned-image background (Lower is better): width 32 → 48 | Physical novel-camera foreground (Lower is better): width 32 → 48 |
|---|---:|---:|---:|
| Car | 0.008634 → 0.008262 | 0.009716 → 0.009103 | 0.170603 → 0.161938 |
| Bench | 0.010840 → 0.007069 | 0.010657 → 0.010086 | 0.115897 → 0.116664 |
| Streetlamp | 0.008193 → 0.006295 | 0.010295 → 0.007692 | 0.101630 → 0.097933 |
| Apple | 0.009537 → 0.005426 | 0.008690 → 0.006405 | 0.087988 → 0.075187 |

Mean per-object learned final-image PSNR (Higher is better) changes by **+2.04 dB (Higher is better)**; physical novel-camera foreground PSNR (Higher is better) changes by **+0.40 dB (Higher is better)**. These are arithmetic means of per-object scores rather than pooled-pixel scores.

Mean residual first-difference RMS (Lower is better) changes by **-27.3%** for text→image background, **-15.4%** for learned-image background, and **-5.1%** for physical novel-camera foreground. Negative percentages mean less high-frequency residual error. These target-relative scores also include structured errors from missing details or misplaced geometry, so they are not a pure noise estimate. Use the side-by-side previews to judge appearance. The activation comparison remains deferred.

[Shared model details](neural-radiance-cycle-v2-model-details.html). Artifacts: `output/radiance-cycle-v2-four-objects-width48-steps-3000-1750-1750-1750`. Thirteen notebook tests pass, including constant-bias/checkerboard/boundary-mask diagnostics. Full same-notebook fresh-kernel execution completed with 23 code cells.

In this run, more capacity reduces image speckle: mean background residual first-difference RMS (Lower is better) drops 27.3% for text→image and 15.4% for the learned final image. Physical novel-camera foreground residual first-difference RMS (Lower is better) drops only 5.1%, and the physically rendered fields remain visibly mottled. Physical foreground PSNR (Higher is better) improves for car, bench, and apple, while streetlamp declines by 0.09 dB (Higher is better). The gain is stronger in the learned images than in the 3D field, and is not uniform across objects.

Presentation and file consolidation: the capacity comparison now explicitly shows image→six views for all four objects, with mesh targets and width-32/width-48 predictions in complete 2×3 camera grids. Both model sizes share the existing model-details report. Residual diagnostics and preview code live in `radiance_cycle/experiment.py`, with tests in `tests/test_radiance_cycle.py`; the five extra report/helper/test files were removed. Saved outputs and HTML were refreshed from existing checkpoints without retraining. All thirteen tests pass.
