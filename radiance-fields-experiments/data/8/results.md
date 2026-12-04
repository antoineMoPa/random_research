## Result: experiment 4 → 8

Same width 148, data, seed and losses. Pretraining LR 0.001, joint LR 0.0001; 1× stage updates. Direct-field comparator reused unchanged.

| Object | First-image PSNR (Higher is better), dB (Higher is better) | Six-view PSNR (Higher is better), dB (Higher is better) | Final-image PSNR (Higher is better), dB (Higher is better) | Physical foreground PSNR (Higher is better), dB (Higher is better) |
|---|---:|---:|---:|---:|
| Car | 22.38 → 49.13 | 13.26 → 13.32 | 14.46 → 44.08 | 11.83 → 14.59 |
| Bench | 27.46 → 44.30 | 16.89 → 17.10 | 19.50 → 41.67 | 15.31 → 18.40 |
| Streetlamp | 27.72 → 41.77 | 20.52 → 21.16 | 19.69 → 40.77 | 16.13 → 19.69 |
| Apple | 28.78 → 45.07 | 14.67 → 14.84 | 20.80 → 42.27 | 18.50 → 20.30 |

Mean learned-image gain (three outputs), PSNR (Higher is better): **+14.11 dB (Higher is better)**. Physical foreground PSNR (Higher is better): **+2.81 dB (Higher is better)**.

Mean high-frequency residual RMS changes (Lower is better): text→image background **-52.4%**, learned-image background **-65.1%**, physical foreground **-0.6%**. Negative percentages indicate less residual variation. Structured detail/geometry errors also contribute; this is not pure stochastic noise. No generalization or repeated-seed claim is made.
