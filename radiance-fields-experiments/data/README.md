# Numbered radiance-field experiments

Only numbered `.ipynb` files live in `radiance-fields-experiments/`. All support files live here, under `data/`:

- `radiance_cycle/`: shared models, mesh/USD loading, training, measurements, and report generation.
- `tests/`: shared regression tests.
- `requirements.txt`: dependency entry point.
- `1/`: the locked experiment-1 reports, observations, HTML, provenance record, and local runs.
- `2/`: experiment-2 reports, measurements, HTML, and local runs.
- `build-state.json`: export cache, maintained by `make notebooks`.

## Versions

[Experiment 1](../1.ipynb) is the committed width-48 baseline from `6df884f`, including its saved earlier comparisons. Its numerical outputs and checkpoint bytes are preserved. Paths were adjusted for this layout. Its notebook metadata marks it locked, so automatic HTML builds use saved outputs even with `--force`; intentional training requires explicitly unlocking it first.

[Experiment 2](../2.ipynb) widens 48 → 72. The chain grows 2,976,040 → 4,587,760 trainable parameters (+54.2%); including the independent coordinate/text field comparator, trainable parameters grow 3,075,132 → 4,726,476 (+53.7%). GELU, four objects, targets, camera layout, 64×64 images, 32³ fields, eight tokens, four heads, two blocks, losses, seeds, and training steps stay fixed. The activation ablation is deferred.

The schedule is 3,000 coordinate/text→field steps, 1,750 updates for each stage on clean target inputs, 1,750 full-chain fine-tuning steps, then 1,750 extra full-chain steps. Pretraining uses LR 0.002; full-chain training restarts Adam at LR 0.0002, and continuation preserves its moments. There is no single image→field module: it is image→six views→field. Every experiment shows the six-view target and both compared predictions explicitly.

## Reproduce or inspect

From the repository root:

```sh
.venv/bin/python -m pip install -r radiance-fields-experiments/data/requirements.txt
PYTHONPATH=radiance-fields-experiments/data .venv/bin/python -m radiance_cycle.fetch_assets
PYTHONPATH=radiance-fields-experiments/data .venv/bin/python -m unittest discover -s radiance-fields-experiments/data/tests -v
make serve
```

Open `1.ipynb` or `2.ipynb` in Jupyter. Saved outputs can be inspected without tensor files. Frozen MiniLM weights are cached under the repository's `.venv/model-cache`; set `OFFLINE=False` for the first download. Source meshes and the pinned, attributed apple remain in the existing shared asset locations, outside the numbered listing.

Experiment 2 reads the exact locked width-48 checkpoint and checks its SHA-256 before comparison. If a fresh clone has no local tensors, experiment 2 can regenerate targets and the reference recipe under `data/2/runs/` without executing or writing experiment 1. `RETRAIN=True` affects experiment 2 only. Model reports state exact parameter counts and FP32 storage; the frozen encoder is excluded from those trainable counts.

Model files, optimiser states, intermediates, and generated per-step previews live under `data/<number>/runs/` and are ignored by Git. Reviewable metrics, model reports, and HTML live under `data/<number>/`; figures and scores are also embedded in each notebook. `make notebooks NOTEBOOK_ARGS="--only radiance-fields-experiments"` builds only this series; it discovers numbered notebooks in numeric order and exports to `data/<number>/index.html`. It never discovers notebooks inside `data/`.

## Reading the measurements

Every displayed PSNR (Higher is better) uses dB (Higher is better). Embedding MSE (Lower is better) and cosine (Higher is better) measure reconstruction of a vector, not language generation. The physical volume renderer is independent of the learned field→image decoder, so clean learned images do not establish accurate geometry.

RGB residual RMSE (Lower is better) and residual first-difference RMS (Lower is better) are measured inside fixed target-defined foreground/background regions. Adjacent pairs crossing a region boundary are excluded. High-frequency residuals can reflect structured geometry/detail errors as well as speckle, so this is not a pure stochastic-noise estimate. Previews use the same colour scale, novel camera, and 4× absolute text→image error magnification.

## Adding the next version

Create the next integer notebook, such as `3.ipynb`, and use `data/3/` for all its reports and runs. Keep the locked predecessor's saved outputs and tensors as the comparison reference. Record configuration, schedule, seeds, source commit, and dataset/checkpoint hashes in the version's data folder. Do not add loose support files beside numbered notebooks.

## Sequential capacity sweep

`radiance_cycle.capacity_sweep` creates new numbered notebooks from the completed experiment-2 recipe. Every new version verifies its predecessor checkpoint and the unchanged dataset hash. It chooses a width divisible by four whose actual combined trainable parameter count is closest to 1.5× the predecessor. Training still uses 3,000 / 1,750 / 1,750 / 1,750 updates and GELU; only checkpoint reporting is reduced to first/final phase updates to limit storage.

The sweep records live state and a cross-version table in `sweep/summary.json` and `sweep/summary.md`. The stop rule requires two successive mean gains below 0.5 dB (Higher is better) across text-image, six-view, and final-image PSNR (Higher is better), with physical foreground PSNR (Higher is better) gains below 0.2 dB (Higher is better). One seeded fit per width is evidence for this fixed training budget, not a capacity-only scaling law or a generalization result.

The controller accepts an absolute `--hard-deadline` Unix timestamp. Training checks a soft deadline two minutes earlier, leaving room to save partial state and reports; a separate watchdog terminates the active kernel at the hard deadline. A new complete run is not admitted if the recent duration predicts it cannot fit. Deadline/failed notebooks are marked explicitly and automatic builds export their partial outputs without restarting them. No incomplete run contributes final comparison metrics.


The completed sweep is summarized in [the rendered overview](sweep/index.html). Experiments 3 (width 104) and 4 (width 148) both regressed under the fixed recipe; the sweep stopped after those two increases, approximately 20 minutes into its one-hour budget. Width 72 was the best version under that fixed recipe; see the subsequent training-recipe sweep below. At width 148, the six-view output was saturated and effectively identical across objects, supporting a training-stability diagnosis rather than an intrinsic model-capacity ceiling.

## Learning-rate and training-budget sweep

`radiance_cycle.capacity_sweep --training-sweep --hard-deadline <Unix timestamp>` tests the failed large-model recipes without changing their widths or data. It first screens width 104 at half/quarter chain learning rates and at twice the original phase steps with the original rate. It transfers the better screened lower rate to width 148, then combines that rate with longer training at widths 104/148 as the remaining hour permits. The direct coordinate-field comparator is copied from the same-sized original run and stays fixed.

Both pretraining and full-chain rates are scaled together; joint training retains the 0.1× pretraining rate and continuation preserves its optimizer state. This tests training recipes rather than isolating individual stages' LR sensitivity. Runs from scratch use the same initialization seed. Doubled-budget runs save their 1,750-step midpoint, enabling comparison against the matching shorter recipe's pretraining trajectory.

The live table and stop record are in `training-sweep/summary.md` and `training-sweep/summary.json`; final numbered reports include all image, six-view, physical, embedding, and residual diagnostics. The same two-minute clean-stop reserve and independent hard-deadline watchdog apply. Conditions that cannot fit the remaining time are skipped rather than presented as completed. These are one-seed comparisons; they do not establish statistical uncertainty or unseen-object generalization.

Retained experiments 5–9 are compared in [the rendered recipe overview](training-sweep/index.html). Width 104 with half LR and doubled chain phases (experiment 9) achieves final-image PSNR (Higher is better) of 54.14 dB (Higher is better). Original-rate doubled training (experiment 7) leads physical foreground PSNR (Higher is better), at 18.29 dB (Higher is better). The original sweep finished in 52 minutes; width-148 doubled training was omitted under the original one-hour deadline.

**Current baseline: [experiment 9](../9.ipynb)**, width 104, pretraining LR 0.001, joint/continuation LR 0.0001, and 3,500 updates per chain phase. Its saved outputs and checkpoint are locked. Experiment 10 and its supporting files were removed at user request; the next numbered experiment is 10.
