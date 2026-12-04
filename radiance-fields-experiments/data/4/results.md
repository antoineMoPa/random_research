## Result: experiment 3 → 4

Matched update budget, targets, seeds, activations, and optimizer policy. Each width is one seeded fit.

| Object | First-image PSNR (Higher is better), dB (Higher is better) | Six-view PSNR (Higher is better), dB (Higher is better) | Final-image PSNR (Higher is better), dB (Higher is better) | Physical foreground PSNR (Higher is better), dB (Higher is better) |
|---|---:|---:|---:|---:|
| Car | 21.49 → 22.38 | 23.65 → 13.26 | 24.50 → 14.46 | 14.64 → 11.83 |
| Bench | 20.68 → 27.46 | 22.55 → 16.89 | 21.53 → 19.50 | 17.07 → 15.31 |
| Streetlamp | 28.93 → 27.72 | 29.04 → 20.52 | 34.42 → 19.69 | 19.38 → 16.13 |
| Apple | 23.37 → 28.78 | 22.45 → 14.67 | 27.58 → 20.80 | 17.74 → 18.50 |

Mean learned-image gain (three outputs), PSNR (Higher is better): **-4.50 dB (Higher is better)**. Physical foreground PSNR (Higher is better): **-1.77 dB (Higher is better)**.

Mean high-frequency residual RMS changes (Lower is better): text→image background **-64.9%**, learned-image background **+42.0%**, physical foreground **-4.7%**. Negative percentages indicate less residual variation. Structured detail/geometry errors also contribute; this is not pure stochastic noise. No generalization or repeated-seed claim is made.


## Sweep decision

The stopping rule fired on two regressions, not on a smooth capacity plateau. Width 72 remains the best tested model under this fixed recipe. Width 104 had poor image pretraining; width 148 saturated its image→six-views output and lost object distinctions. This points to a training/optimization limit at the unchanged schedule and learning rates, not proof of an intrinsic parameter ceiling. The reduced physical high-frequency residuals do not imply better geometry: collapsed or blurred predictions can lower that score while fidelity worsens.

[Across-version summary](../sweep/summary.md). The sweep stopped at 14:07 UTC, approximately 20 minutes after the request and before the 14:47 UTC hard deadline. Both completed versions retain their final checkpoints, all configured optimizer updates, and full six-view comparisons.
