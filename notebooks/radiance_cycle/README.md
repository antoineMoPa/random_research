# Modular radiance-field experiment

Open `../neural-radiance-cycle.ipynb` with the project’s Python environment and Run All, or run from the repository root:

```sh
.venv/bin/python -m pip install -r notebooks/requirements-radiance-cycle.txt
PYTHONPATH=notebooks MPLBACKEND=Agg .venv/bin/python -m radiance_cycle.run
PYTHONPATH=notebooks .venv/bin/python -m unittest discover -s notebooks/tests -v
```

The runner uses locally cached MiniLM weights. Add `--allow-download` for a first download. Defaults fit three known objects at 64×64 image resolution and a 32³ field: 2,400 direct-field steps, 600 independent-stage steps, then 1,400 joint steps. Increase resolution/steps in the notebook for subsequent experiments. This is a fitting experiment, not an unseen-text generator or a benchmark against other representations.

All stages are dense layers plus attention, without norm layers. Direct coordinate fitting includes fixed sinusoidal position features. No original text/object identity bypasses the image or field intermediates.

## Tensor contract

| Stage file | Input | Output |
|---|---|---|
| `text_to_image.pt` | `[B,384]` raw pooled MiniLM embedding | `[B,S,S,3]` isometric RGB |
| `image_to_multiview.pt` | isometric RGB | `[B,2S,3S,3]` six-view grid |
| `multiview_to_field.pt` | six-view grid | `[B,N,N,N,4]` radiance grid |
| `field_to_image.pt` | radiance grid | isometric RGB (learned renderer) |
| `image_to_text.pt` | isometric RGB | `[B,384]` embedding |

Image range is [0,1], background `(0.068,0.073,0.101)`, vertical axis up (`origin='lower'`). Isometric yaw/pitch is `(139°,35.26438968°)`. Face-grid order is `-X, +X, -Y / +Y, -Z, +Z` (camera positions, looking toward the origin). Cameras are orthographic, frame half-size 1.08. Meshes are centered and their longest extent maps to 1.65 within the field cube `[-1,1]³`.

Field axes are world X/Y/Z; channels are RGB and opacity across one grid spacing `h=2/(N-1)`. Density is `-log(1-alpha_ref)/h`. Surface samples rasterize a one-cell-thick shell with diffuse shading baked into RGB. This approximation can thicken glass and lose thin geometry. It is view-independent and does not reproduce mesh specular lighting. `render_field` physically integrates the field with trilinear sampling; density does not change with the ray-step count. The learned field→image stage can reproduce a target despite a poor field: compare physical novel-camera renders too.

## Checkpoints and independent use

`output/radiance-cycle/stages/{independent,joint}-NNNNN/` contains five self-contained stage files, `training.pt` (config, weights, Adam state, phase/step/history), `intermediates.pt` (all full-chain outputs), and `preview.png`. Reporting saves step 1, each 250 steps, and each phase's final step. Model tensors stay local and are ignored by Git; the notebook embeds the result figures and metrics. Rerunning regenerates checkpoints; copy a run to a new directory before changing its configuration.

```python
from radiance_cycle.core import load_module
folder = 'output/radiance-cycle/stages/joint-01400/'
text_to_image = load_module(folder + 'text_to_image.pt')
image_to_text = load_module(folder + 'image_to_text.pt')
field_to_image = load_module(folder + 'field_to_image.pt')
image = text_to_image(embedding)                 # only this module is needed
vector = image_to_text(image)
model_vector = image_to_text(field_to_image(field))
```

`Cycle.run(value, start='multiview_to_field', end='image_to_text')` also runs any contiguous subset. There is no tokenizer or language decoder at the output: “text” always means the current embedding. A pretrained replacement needs an explicit adapter matching this contract.

This notebook runs independently of other notebooks: it builds targets from local mesh assets and frozen text embeddings, trains its own stages, and exports its own results. The notebook reuses saved artifacts by default and checks tensor configuration compatibility. Set `RETRAIN=True` or choose a fresh `ARTIFACTS` directory after changing training code, targets, or hyperparameters. The CLI always starts a fresh run. Intermediate checkpoints include optimizer state for inspection or manual continuation; the runner has no automatic resume option.

Joint fine-tuning restarts Adam at one tenth the independent-stage learning rate, protecting the learned decoders while their inputs shift from teacher tensors to predicted tensors. Cycle initialization uses its own fixed seed, independent of direct-fit training length.

Each face of the six-view target is 64×64 (the full grid is 192×128). Training uses 640,000 surface samples per object. Saved HTML results are linked from the homepage’s Notebooks section.
