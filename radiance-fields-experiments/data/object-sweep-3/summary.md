# Object-count sweep

Status: **pool_exhausted**. All vetted optional objects passed; no quality boundary has been established.

Fixed four-object physical-render baseline; foreground RGB RMSE (Lower is better) may increase by at most 15%. One seed, unchanged width/LR/step counts. No unseen-object claim.

| Experiment | Objects | Mean foreground RMSE (Lower is better) | Limit (Lower is better) | Decision |
|---|---:|---:|---:|---|
| [20](../../20.ipynb) | 14 | 0.135952 | 0.159368 | PASS |
| [21](../../21.ipynb) | 15 | 0.139712 | 0.159368 | PASS |

## Findings

Largest accepted completed catalog: **experiment 21, 15 objects**.
No 15% quality failure was observed among the completed conditions. The running controller exhausted its original candidate list; four further vetted candidates are queued, but disk space is below the reserve required to start another fit. This is a lower bound on the accepted catalog size, not a discovered capacity ceiling.

[Pinned optional meshes, source hashes and attributions](../radiance_cycle/assets.json).

The gate uses physical volume renders at three held-out camera angles, with target-defined foreground masks. Each original object keeps its four-object error anchor. New objects must fit the absolute worst-original-object error allowance and the all-object mean allowance; accepted new objects then keep fixed anchors. This prevents a lower mean hiding a single-object regression. The figures below are separate from the standalone notebooks.

| Experiment | Objects | Final-image PSNR (Higher is better), dB (Higher is better) | Physical foreground PSNR (Higher is better), dB (Higher is better) | Mean physical foreground RMSE (Lower is better) |
|---|---:|---:|---:|---:|
| [10](../../10.ipynb) | 4 | 54.14 | 17.33 | 0.138581 |
| [19](../../19.ipynb) | 13 | 46.46 | 17.49 | 0.136236 |
| [20](../../20.ipynb) | 14 | 45.21 | 17.59 | 0.135952 |
| [21](../../21.ipynb) | 15 | 44.87 | 17.38 | 0.139712 |

The run uses one seed. Numeric tolerance is not a guarantee of subjective visual equivalence; the physical previews show the practical change. High-frequency residuals include geometry/detail errors as well as speckle.

![Physical quality and residuals](quality.png)

![Physical voxel-field renders](physical-comparison.png)
