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
