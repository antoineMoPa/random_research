# Sequential capacity sweep

Started: 2026-12-03T13:47:03+00:00. Hard deadline: 2026-12-03T14:47:03+00:00.
Status: **complete**. Stop reason: diminishing_returns: two successive weak image and physical gains.

Matched 3,000 coordinate-field / 1,750 each-stage / 1,750 full-chain / 1,750 extra full-chain updates. GELU, four target objects, resolutions, heads, tokens, blocks, losses, and seeds are held fixed. Stop on two successive mean image gains below 0.5 dB (Higher is better) in PSNR (Higher is better), with physical gains below 0.2 dB (Higher is better). Also stop before another complete run cannot fit the remaining hour. The last two minutes are reserved for clean shutdown and reports.

| Experiment | Width | Trainable parameters | Mean image gain PSNR (Higher is better), dB (Higher is better) | Physical gain PSNR (Higher is better), dB (Higher is better) | Minutes | Status |
|---|---:|---:|---:|---:|---:|---|
| [3](../../000003.ipynb) | 104 | 7,078,796 | -24.91 | -0.33 | 5.2 | complete |
| [4](../../000004.ipynb) | 148 | 10,594,132 | -4.50 | -1.77 | 7.4 | complete |

One seed per width; negative high-frequency residual changes mean improvement (Lower is better). Per-object scores, noise diagnostics, six-view grids, previews, and provenance are in each numbered notebook and its data folder.

## Absolute scores across the sweep

| Experiment | Width | Text-image PSNR (Higher is better), dB (Higher is better) | Six-view PSNR (Higher is better), dB (Higher is better) | Final-image PSNR (Higher is better), dB (Higher is better) | Physical foreground PSNR (Higher is better), dB (Higher is better) |
|---|---:|---:|---:|---:|---:|
| [2](../../000002.ipynb) | 72 | 50.16 | 49.25 | 50.36 | 17.54 |
| [3](../../000003.ipynb) | 104 | 23.62 | 24.42 | 27.01 | 17.21 |
| [4](../../000004.ipynb) | 148 | 26.59 | 16.34 | 18.61 | 15.44 |

The stopping rule fired on two regressions, not on a smooth capacity plateau. Width 72 remains the best tested model under this fixed recipe. Width 104 had poor image pretraining; width 148 saturated its image→six-views output and lost object distinctions. This points to a training/optimization limit at the unchanged schedule and learning rates, not proof of an intrinsic parameter ceiling. The reduced physical high-frequency residuals do not imply better geometry: collapsed or blurred predictions can lower that score while fidelity worsens.


![Across-version metrics](metrics.png)
