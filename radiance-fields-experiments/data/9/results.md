## Result: experiment 3 → 9

Same width 104, data, seed and losses. Pretraining LR 0.001, joint LR 0.0001; 2× stage updates. Direct-field comparator reused unchanged.

| Object | First-image PSNR (Higher is better), dB (Higher is better) | Six-view PSNR (Higher is better), dB (Higher is better) | Final-image PSNR (Higher is better), dB (Higher is better) | Physical foreground PSNR (Higher is better), dB (Higher is better) |
|---|---:|---:|---:|---:|
| Car | 21.49 → 49.60 | 23.65 → 49.36 | 24.50 → 52.99 | 14.64 → 14.49 |
| Bench | 20.68 → 56.12 | 22.55 → 50.38 | 21.53 → 54.39 | 17.07 → 17.95 |
| Streetlamp | 28.93 → 55.61 | 29.04 → 48.37 | 34.42 → 53.57 | 19.38 → 18.52 |
| Apple | 23.37 → 59.91 | 22.45 → 56.33 | 27.58 → 55.63 | 17.74 → 18.38 |

Mean learned-image gain (three outputs), PSNR (Higher is better): **+28.51 dB (Higher is better)**. Physical foreground PSNR (Higher is better): **+0.13 dB (Higher is better)**.

Mean high-frequency residual RMS changes (Lower is better): text→image background **-91.7%**, learned-image background **-88.4%**, physical foreground **+1.6%**. Negative percentages indicate less residual variation. Structured detail/geometry errors also contribute; this is not pure stochastic noise. No generalization or repeated-seed claim is made.
