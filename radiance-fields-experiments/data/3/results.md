## Result: experiment 2 → 3

Matched update budget, targets, seeds, activations, and optimizer policy. Each width is one seeded fit.

| Object | First-image PSNR (Higher is better), dB (Higher is better) | Six-view PSNR (Higher is better), dB (Higher is better) | Final-image PSNR (Higher is better), dB (Higher is better) | Physical foreground PSNR (Higher is better), dB (Higher is better) |
|---|---:|---:|---:|---:|
| Car | 49.22 → 21.49 | 52.12 → 23.65 | 50.56 → 24.50 | 14.38 → 14.64 |
| Bench | 49.98 → 20.68 | 50.10 → 22.55 | 51.41 → 21.53 | 17.94 → 17.07 |
| Streetlamp | 48.20 → 28.93 | 45.22 → 29.04 | 47.68 → 34.42 | 18.82 → 19.38 |
| Apple | 53.25 → 23.37 | 49.56 → 22.45 | 51.78 → 27.58 | 19.01 → 17.74 |

Mean learned-image gain (three outputs), PSNR (Higher is better): **-24.91 dB (Higher is better)**. Physical foreground PSNR (Higher is better): **-0.33 dB (Higher is better)**.

Mean high-frequency residual RMS changes (Lower is better): text→image background **+680.8%**, learned-image background **+407.1%**, physical foreground **-4.1%**. Negative percentages indicate less residual variation. Structured detail/geometry errors also contribute; this is not pure stochastic noise. No generalization or repeated-seed claim is made.


## Sweep decision

The stopping rule fired on two regressions, not on a smooth capacity plateau. Width 72 remains the best tested model under this fixed recipe. Width 104 had poor image pretraining; width 148 saturated its image→six-views output and lost object distinctions. This points to a training/optimization limit at the unchanged schedule and learning rates, not proof of an intrinsic parameter ceiling. The reduced physical high-frequency residuals do not imply better geometry: collapsed or blurred predictions can lower that score while fidelity worsens.

[Across-version summary](../sweep/summary.md). The sweep stopped at 14:07 UTC, approximately 20 minutes after the request and before the 14:47 UTC hard deadline. Both completed versions retain their final checkpoints, all configured optimizer updates, and full six-view comparisons.
