# Random research

The active radiance experiment is the original three-object cycle (van, bench, streetlamp). Keep that baseline fixed for a commit before adding objects. The [six-object experiments](graveyard/radiance-cycle-six-objects/README.md) remain archived.

## Run on another machine

Use Python 3.13 (the version used to validate this setup), Git, and a browser with WebGL 2. The original three mesh assets, Python experiment sources, shared JavaScript library sources, and browser-ready builds are in Git. Checkpoints, model caches, downloaded Sand3D sources, and generated voxel grids stay local.

From the repository root on macOS or Linux:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-repro.txt
make serve
```

On Windows, use `py -3.13 -m venv .venv`, replace `.venv/bin/python` with `.venv\Scripts\python.exe`, and run `python scripts/serve.py` with the environment activated. Follow the localhost Jupyter URL printed by the server; token/password authentication is disabled while the server stays bound to 127.0.0.1. The website defaults to port 8000 and Jupyter to 8888; busy ports are skipped.

`requirements-repro-constraints.txt` records the tested direct dependency versions. It is not a complete transitive/platform lock. GPU/backend differences can affect results; use the notebook's CPU option when comparing with CPU experiments. Platform-specific PyTorch installation may require adjusting its installation source.

Open `notebooks/neural-radiance-cycle.ipynb`. Saved outputs show the baseline without training. A fresh clone has no checkpoint tensors: set `OFFLINE=False` for the first public MiniLM model download, then Run All to build targets and reproduce the fit. Afterwards, `OFFLINE=True` reuses cached text weights. The existing dataset is exactly three objects; Sand3D is not required for this notebook. `RETRAIN=True` deliberately regenerates its results. Preserve an old run directory before changing settings.

Radiance-field versions are in `radiance-fields-experiments/`: `1.ipynb` is the locked width-48 baseline and `2.ipynb` tests width 72. Only numbered notebooks appear at that level; reports, code, tests, HTML, and local runs live in `radiance-fields-experiments/data/`. See [the experiment guide](radiance-fields-experiments/data/README.md). Locked notebooks export saved outputs without automatic execution.

`make notebooks` executes unfinished or changed notebooks before exporting HTML, so use it when you intend to run those experiments. The saved static pages can be viewed through `make serve` without retraining.

## Rebuild our shared browser library

The library lives in `lib/shader-neural/`. Its TypeScript sources, compiler configuration, lockfile, and browser-ready `dist/` files belong in Git: research pages import those ES modules directly. Keep `node_modules/` ignored.

```sh
cd lib/shader-neural
npm ci --ignore-scripts
npm run build
```

Use Node.js with npm 9 or newer for the checked-in v3 lockfile; the lockfile pins the TypeScript compiler. For the WebGL regression checks, serve the repository and open `/lib/shader-neural/tests/gpu-residency.html`. The browser needs WebGL 2 and `EXT_color_buffer_float` for GPU training.

## Optional Sand3D data reproduction

These tools prepare a separate dataset. They do not add objects to the active radiance notebook.

```sh
.venv/bin/python scripts/download_sand3d.py
.venv/bin/python scripts/voxelize_sand3d.py --resolution 128 --workers 2
```

The downloader replays `scripts/sand3d-assets.json`, with pinned repository revisions, per-file SHA-256 hashes, sizes, licenses, and attribution. The current manifest has about 1.59 GB of source files; the default source download cap is 3 GB. Voxel grids need additional space. Existing matching downloads are reused; mismatches stop the operation. No private credentials are required for the selected public sources.

The voxelizer writes sparse color/opacity grids under `data/voxels/` and invokes `export_sand3d_training.py` to create `data/training.jsonl` and the selection report. Exported training records retain source/text/color provenance and apply the chromatic source-color policy in `sand3d_selection.py`. Appearance parsing lives in `sand3d_materials.py`; captions and text hashes live in `sand3d_metadata.py`.

`curate_sand3d.py` can inspect/filter an existing selection. Its `--discover` mode and `download_sand3d.py --discover` choose new assets and can rewrite the manifest; leave discovery off when replaying the committed dataset. USD parsing requires the `usd-core` dependency in the reproduction requirements. All downloaded/generated `data/` files remain ignored; commit the scripts and pinned manifest.

## Checks

```sh
PYTHONPATH=radiance-fields-experiments/data .venv/bin/python -m unittest discover -s radiance-fields-experiments/data/tests -v
.venv/bin/python -m unittest discover -s scripts/tests -v
```

The script tests use small local fixtures and mocked download responses, not the multi-gigabyte dataset. See the [baseline picker](pages/experiments/baseline-options.html), [active notes](notebooks/neural-radiance-cycle-observations.md), and [archive](graveyard/radiance-cycle-six-objects/README.md) for experiment context.
