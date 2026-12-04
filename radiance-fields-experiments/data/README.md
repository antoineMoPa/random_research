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

**Four-object recipe source: [experiment 9](../9.ipynb)**, width 104, pretraining LR 0.001, joint/continuation LR 0.0001, and 3,500 updates per chain phase. Its saved outputs and checkpoint are locked. The current standalone four-object reference is experiment 10; the removed width-148 trial previously using that number is not part of this series.

[Experiment 10](../10.ipynb) repeats the experiment-9 chain recipe in a standalone notebook: width 104, pretraining LR 0.001, joint/continuation LR 0.0001, and 3,500 steps per chain phase. It has completed training and reproduces all experiment-9 metrics exactly, with its own copy of the fixed dataset and coordinate/text field fit under `10/runs/`. It shows only its own predictions beside mesh targets, with absolute metrics and residual diagnostics. No earlier-experiment comparisons are displayed.

## Sequential object additions

`PYTHONPATH=radiance-fields-experiments/data .venv/bin/python -m radiance_cycle.object_series --run --hard-deadline <absolute Unix timestamp>` completes experiment 10, freezes its physical-render measurements, then trains one additional object per numbered notebook. Experiment 11 adds the pinned, source-colored bench vise; the declared subsequent order is espresso machine, kick scooter, cash register, microscope, metronome, then pedal trash bin. Each source was verified locally for its pinned hash and authored colors before observing the addition results. The model, losses, seeds, LR and 3,500-update chain phases stay fixed. Original target tensors remain bit-identical, including embeddings. Each candidate is trained from scratch; new targets and a refitted coordinate/text comparator are isolated under its own `runs/` tree.

The stop gate limits physical novel-camera foreground RGB RMSE (Lower is better) to 115% of each original object's four-object error. Newly accepted objects keep their first accepted errors as fixed anchors. A new object's error must also fit within 115% of the worst original object's error; the all-object mean must fit within 115% of the original mean. Ratios use linear RGB errors rather than percentages of logarithmic PSNR (Higher is better) in dB (Higher is better). Residual first-difference RMS (Lower is better) and visual renders are reported separately. Stop at the first failure; preserve the failed trial and do not train the next addition.

The absolute 90-minute deadline is 2026-12-04 05:06:07 UTC for this run. Training checks a two-minute-earlier soft deadline, and the controller terminates its own kernel/child before the hard deadline if needed. Admission checks leave time for reporting and preserve free disk space. Live state, frozen baseline/anchors and the final report live in `object-sweep/`. Standalone notebooks contain only their own predictions and mesh targets.

Rebuild the completed object-study overview and verify its saved checkpoints without training: `.venv/bin/python radiance-fields-experiments/data/object-sweep/render_report.py`. It requires the local ignored tensor files and refuses an unfinished study.

### Completed object study

[Open the physical-render comparison and quality report](object-sweep/index.html). Experiment 10 retrains the four-object recipe and matches every experiment-9 metric exactly. Experiments 11–15 add bench vise, espresso machine, kick scooter, cash register, and microscope, respectively. All five additions pass the fixed quality gate. **Experiment 15 is the largest accepted catalog: nine objects**, with mean physical foreground RGB RMSE (Lower is better) 0.14076 versus the four-object reference's 0.13858 (+1.6%). The worst increase against any existing object's fixed anchor is 2.9%, below 15%.

The controller stopped because another complete addition would not fit the original 90-minute deadline. No 15% quality boundary was discovered, and no ten-object training run started. This establishes acceptance through nine objects for this seed and recipe, rather than a capacity ceiling. All completed notebooks have saved outputs and locked export metadata; the original experiment 9 and its data remain unchanged.
