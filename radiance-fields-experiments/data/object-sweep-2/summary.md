# Object-count sweep

Status: **time_limit**. A further complete addition is not predicted to fit the original 90-minute limit.

Fixed four-object physical-render baseline; foreground RGB RMSE (Lower is better) may increase by at most 15%. One seed, unchanged width/LR/step counts. No unseen-object claim.

| Experiment | Objects | Mean foreground RMSE (Lower is better) | Limit (Lower is better) | Decision |
|---|---:|---:|---:|---|
| [16](../../000016.ipynb) | 10 | 0.139806 | 0.159368 | PASS |
| [17](../../000017.ipynb) | 11 | 0.139292 | 0.159368 | PASS |
| [18](../../000018.ipynb) | 12 | 0.136437 | 0.159368 | PASS |
| [19](../../000019.ipynb) | 13 | 0.136236 | 0.159368 | PASS |

## Findings

Largest accepted completed catalog: **experiment 19, 13 objects**.
No 15% quality failure was observed among the completed conditions. The study stopped before a further full addition could fit the original 90-minute budget; this is a lower bound on the accepted catalog size, not a discovered capacity ceiling.

[Pinned optional meshes, source hashes and attributions](../radiance_cycle/assets.json).

The gate uses physical volume renders at three held-out camera angles, with target-defined foreground masks. Each original object keeps its four-object error anchor. New objects must fit the absolute worst-original-object error allowance and the all-object mean allowance; accepted new objects then keep fixed anchors. This prevents a lower mean hiding a single-object regression. The figures below are separate from the standalone notebooks.

| Experiment | Objects | Final-image PSNR (Higher is better), dB (Higher is better) | Physical foreground PSNR (Higher is better), dB (Higher is better) | Mean physical foreground RMSE (Lower is better) |
|---|---:|---:|---:|---:|
| [10](../../000010.ipynb) | 4 | 54.14 | 17.33 | 0.138581 |
| [15](../../000015.ipynb) | 9 | 50.93 | 17.22 | 0.140762 |
| [16](../../000016.ipynb) | 10 | 48.66 | 17.25 | 0.139806 |
| [17](../../000017.ipynb) | 11 | 48.96 | 17.29 | 0.139292 |
| [18](../../000018.ipynb) | 12 | 47.76 | 17.51 | 0.136437 |
| [19](../../000019.ipynb) | 13 | 46.46 | 17.49 | 0.136236 |

The run uses one seed. Numeric tolerance is not a guarantee of subjective visual equivalence; the physical previews show the practical change. High-frequency residuals include geometry/detail errors as well as speckle.

![Physical quality and residuals](quality.png)

![Physical voxel-field renders](physical-comparison.png)
