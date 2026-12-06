# Object-count sweep

Status: **time_limit**. A further complete addition is not predicted to fit the original 90-minute limit.

Fixed four-object physical-render baseline; foreground RGB RMSE (Lower is better) may increase by at most 15%. One seed, unchanged width/LR/step counts. No unseen-object claim.

| Experiment | Objects | Mean foreground RMSE (Lower is better) | Limit (Lower is better) | Decision |
|---|---:|---:|---:|---|
| [11](../../000011.ipynb) | 5 | 0.135052 | 0.159368 | PASS |
| [12](../../000012.ipynb) | 6 | 0.133182 | 0.159368 | PASS |
| [13](../../000013.ipynb) | 7 | 0.138197 | 0.159368 | PASS |
| [14](../../000014.ipynb) | 8 | 0.130981 | 0.159368 | PASS |
| [15](../../000015.ipynb) | 9 | 0.140762 | 0.159368 | PASS |

## Findings

Largest accepted completed catalog: **experiment 15, 9 objects**.
No 15% quality failure was observed among the completed conditions. The study stopped before a further full addition could fit the original 90-minute budget; this is a lower bound on the accepted catalog size, not a discovered capacity ceiling.

[Pinned optional meshes, source hashes and attributions](../radiance_cycle/assets.json).

The gate uses physical volume renders at three held-out camera angles, with target-defined foreground masks. Each original object keeps its four-object error anchor. New objects must fit the absolute worst-original-object error allowance and the all-object mean allowance; accepted new objects then keep fixed anchors. This prevents a lower mean hiding a single-object regression. The figures below are separate from the standalone notebooks.

| Experiment | Objects | Final-image PSNR (Higher is better), dB (Higher is better) | Physical foreground PSNR (Higher is better), dB (Higher is better) | Mean physical foreground RMSE (Lower is better) |
|---|---:|---:|---:|---:|
| [10](../../000010.ipynb) | 4 | 54.14 | 17.33 | 0.138581 |
| [11](../../000011.ipynb) | 5 | 54.94 | 17.56 | 0.135052 |
| [12](../../000012.ipynb) | 6 | 51.14 | 17.62 | 0.133182 |
| [13](../../000013.ipynb) | 7 | 53.24 | 17.43 | 0.138197 |
| [14](../../000014.ipynb) | 8 | 52.51 | 17.93 | 0.130981 |
| [15](../../000015.ipynb) | 9 | 50.93 | 17.22 | 0.140762 |

The run uses one seed. Numeric tolerance is not a guarantee of subjective visual equivalence; the physical previews show the practical change. High-frequency residuals include geometry/detail errors as well as speckle.

![Physical quality and residuals](quality.png)

![Physical voxel-field renders](physical-comparison.png)
