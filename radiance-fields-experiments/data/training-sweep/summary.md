# Learning-rate and training-budget sweep

Started: 2026-12-04T01:38:17+00:00. Hard deadline: 2026-12-04T02:38:17+00:00.
Status: **complete**; completed budget-adaptive additional condition.

The two factors are pretraining/full-chain learning-rate scale and the number of chain updates. Direct-field fits, model sizes, targets, GELU, seeds, and loss weights remain fixed within each width. One seeded fit per condition; not a repeated-seed or unseen-object benchmark.

| Exp | Width | Pretrain LR | Joint LR | Phase steps | Mean image PSNR (Higher is better), dB (Higher is better) | Final-image PSNR (Higher is better), dB (Higher is better) | Physical foreground PSNR (Higher is better), dB (Higher is better) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| [2](../../000002.ipynb) | 72 | 0.002 | 0.0002 | 1750 | 49.92 | 50.36 | 17.54 | reference |
| [3](../../000003.ipynb) | 104 | 0.002 | 0.0002 | 1750 | 25.01 | 27.01 | 17.21 | reference |
| [4](../../000004.ipynb) | 148 | 0.002 | 0.0002 | 1750 | 20.51 | 18.61 | 15.44 | reference |
| [5](../../000005.ipynb) | 104 | 0.001 | 0.0001 | 1750 | 44.93 | 47.53 | 17.08 | complete |
| [6](../../000006.ipynb) | 104 | 0.0005 | 5e-05 | 1750 | 38.82 | 41.89 | 17.61 | complete |
| [7](../../000007.ipynb) | 104 | 0.002 | 0.0002 | 3500 | 33.90 | 38.88 | 18.29 | complete |
| [8](../../000008.ipynb) | 148 | 0.001 | 0.0001 | 1750 | 34.62 | 42.20 | 18.25 | complete |
| [9](../../000009.ipynb) | 104 | 0.001 | 0.0001 | 3500 | 53.52 | 54.14 | 17.33 | complete |


## Interpretation

At width 104 and the original update count, lowering pretraining/full-chain LR together to 0.001/0.0001 gives mean final-image PSNR (Higher is better) **47.53 dB (Higher is better)**; 0.0005/0.00005 gives **41.89 dB (Higher is better)**. The original same-width recipe gives **27.01 dB (Higher is better)**.

Doubling every chain phase at the original rates gives mean final-image PSNR (Higher is better) **38.88 dB (Higher is better)**. This isolates more training from the learning-rate change.

The best tested recipe by mean PSNR (Higher is better) across the three learned image outputs is **experiment 9**, width 104, pretraining LR 0.001, full-chain LR 0.0001, 2× phase steps. Its mean final-image PSNR (Higher is better) is **54.14 dB (Higher is better)** and physical foreground PSNR (Higher is better) is **17.33 dB (Higher is better)**.

The best physical-foreground recipe is **experiment 7**, width 104, LR 0.002, 2× phase steps, with PSNR (Higher is better) **18.29 dB (Higher is better)**.

The LR screen selects by the three learned image outputs; physical quality is reported separately and can prefer a different recipe. Rate changes affect pretraining and joint phases together, so these runs do not identify a single stage-specific optimum. Each doubled recipe reproduces its matched shorter pretraining prefix exactly; joint training then starts from the longer pretraining endpoint. Direct-field comparators remain bit-identical to their original same-width references.

All runs use one seed. Better image reconstruction does not establish useful 3D geometry or unseen-object generation. Physical renders and target-relative noise scores remain separate checks.

Doubled training at width 148 was not completed within the one-hour budget. No result is claimed for the omitted doubled-width-148 condition.


![Sweep metrics](metrics.png)

Experiment 9 was retained as this recipe sweep’s baseline. The former width-148 quarter-rate trial was deleted at user request and is excluded here; its number was later reused for a standalone four-object notebook. Historical sweep timings remain unchanged.
