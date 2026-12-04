## Result: experiment 3 → 6

Same width 104, data, seed and losses. Pretraining LR 0.0005, joint LR 5e-05; 1× stage updates. Direct-field comparator reused unchanged.

| Object | First-image PSNR (Higher is better), dB (Higher is better) | Six-view PSNR (Higher is better), dB (Higher is better) | Final-image PSNR (Higher is better), dB (Higher is better) | Physical foreground PSNR (Higher is better), dB (Higher is better) |
|---|---:|---:|---:|---:|
| Car | 21.49 → 37.32 | 23.65 → 36.21 | 24.50 → 43.42 | 14.64 → 14.64 |
| Bench | 20.68 → 38.12 | 22.55 → 38.56 | 21.53 → 40.98 | 17.07 → 17.81 |
| Streetlamp | 28.93 → 38.21 | 29.04 → 34.73 | 34.42 → 40.86 | 19.38 → 19.51 |
| Apple | 23.37 → 38.25 | 22.45 → 36.89 | 27.58 → 42.32 | 17.74 → 18.50 |

Mean learned-image gain (three outputs), PSNR (Higher is better): **+13.81 dB (Higher is better)**. Physical foreground PSNR (Higher is better): **+0.41 dB (Higher is better)**.

Mean high-frequency residual RMS changes (Lower is better): text→image background **-56.9%**, learned-image background **-49.3%**, physical foreground **+2.4%**. Negative percentages indicate less residual variation. Structured detail/geometry errors also contribute; this is not pure stochastic noise. No generalization or repeated-seed claim is made.
