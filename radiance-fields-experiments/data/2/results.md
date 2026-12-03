# Experiment 2: width 48 → 72

Same dataset, GELU, resolutions, losses, learning rates, seed policy, and 3,000/1,750/1,750/1,750 update schedule. Width 48 → 72 grows the chain by 54.2% and combined trainable models by 53.7%. This is one fit per width, not an estimate of seed variability or unseen-object generalization.

| Object | Six-view PSNR (Higher is better), dB (Higher is better): 48 → 72 | Learned final-image PSNR (Higher is better), dB (Higher is better): 48 → 72 | Physical foreground PSNR (Higher is better), dB (Higher is better): 48 → 72 |
|---|---:|---:|---:|
| Car | 40.94 → 52.12 | 42.64 → 50.56 | 13.67 → 14.38 |
| Bench | 44.68 → 50.10 | 40.22 → 51.41 | 17.94 → 17.94 |
| Streetlamp | 40.28 → 45.22 | 40.47 → 47.68 | 18.69 → 18.82 |
| Apple | 42.77 → 49.56 | 43.34 → 51.78 | 18.48 → 19.01 |

Mean learned final-image PSNR (Higher is better): **+8.69 dB (Higher is better)**. Mean physical foreground PSNR (Higher is better): **+0.34 dB (Higher is better)**. These are means of per-object scores, not pooled-pixel scores.

| Residual first-difference RMS (Lower is better) | Width 48 → 72 | Change (Lower is better) |
|---|---:|---:|
| Text→image background | 0.006763 → 0.003667 | -45.8% |
| Learned-image background | 0.008322 → 0.003489 | -58.1% |
| Physical novel-camera foreground | 0.112931 → 0.112398 | -0.5% |

Negative percentages indicate lower high-frequency residual error. Structured detail and geometry errors also contribute, so these numbers do not isolate pure stochastic noise. Inspect the six-view and physical-render comparisons above for differences that a mean score can hide. The activation comparison remains deferred.

In this fit, the next capacity increase mainly improves the learned 2D mappings. Mean background residual first-difference RMS (Lower is better) falls 45.8% for text→image and 58.1% for the learned final image, but physical foreground residual first-difference RMS (Lower is better) changes only −0.5%. Physical fields remain visibly mottled despite cleaner images and six-view predictions.
