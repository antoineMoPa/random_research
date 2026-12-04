## Result: experiment 3 → 7

Same width 104, data, seed and losses. Pretraining LR 0.002, joint LR 0.0002; 2× stage updates. Direct-field comparator reused unchanged.

| Object | First-image PSNR (Higher is better), dB (Higher is better) | Six-view PSNR (Higher is better), dB (Higher is better) | Final-image PSNR (Higher is better), dB (Higher is better) | Physical foreground PSNR (Higher is better), dB (Higher is better) |
|---|---:|---:|---:|---:|
| Car | 21.49 → 33.30 | 23.65 → 31.83 | 24.50 → 40.25 | 14.64 → 14.79 |
| Bench | 20.68 → 30.69 | 22.55 → 30.76 | 21.53 → 36.91 | 17.07 → 18.41 |
| Streetlamp | 28.93 → 33.15 | 29.04 → 30.53 | 34.42 → 39.43 | 19.38 → 19.95 |
| Apple | 23.37 → 32.39 | 22.45 → 28.67 | 27.58 → 38.93 | 17.74 → 20.01 |

Mean learned-image gain (three outputs), PSNR (Higher is better): **+8.89 dB (Higher is better)**. Physical foreground PSNR (Higher is better): **+1.09 dB (Higher is better)**.

Mean high-frequency residual RMS changes (Lower is better): text→image background **-31.7%**, learned-image background **-49.7%**, physical foreground **-5.9%**. Negative percentages indicate less residual variation. Structured detail/geometry errors also contribute; this is not pure stochastic noise. No generalization or repeated-seed claim is made.
