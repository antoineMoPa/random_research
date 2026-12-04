## Result: experiment 3 → 5

Same width 104, data, seed and losses. Pretraining LR 0.001, joint LR 0.0001; 1× stage updates. Direct-field comparator reused unchanged.

| Object | First-image PSNR (Higher is better), dB (Higher is better) | Six-view PSNR (Higher is better), dB (Higher is better) | Final-image PSNR (Higher is better), dB (Higher is better) | Physical foreground PSNR (Higher is better), dB (Higher is better) |
|---|---:|---:|---:|---:|
| Car | 21.49 → 45.80 | 23.65 → 42.10 | 24.50 → 49.74 | 14.64 → 14.40 |
| Bench | 20.68 → 43.35 | 22.55 → 44.88 | 21.53 → 46.85 | 17.07 → 18.00 |
| Streetlamp | 28.93 → 43.20 | 29.04 → 39.80 | 34.42 → 45.19 | 19.38 → 17.95 |
| Apple | 23.37 → 44.83 | 22.45 → 45.04 | 27.58 → 48.33 | 17.74 → 17.99 |

Mean learned-image gain (three outputs), PSNR (Higher is better): **+19.91 dB (Higher is better)**. Physical foreground PSNR (Higher is better): **-0.12 dB (Higher is better)**.

Mean high-frequency residual RMS changes (Lower is better): text→image background **-76.5%**, learned-image background **-72.1%**, physical foreground **+3.8%**. Negative percentages indicate less residual variation. Structured detail/geometry errors also contribute; this is not pure stochastic noise. No generalization or repeated-seed claim is made.
