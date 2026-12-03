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

## V2: additional joint training

`../neural-radiance-cycle-v2.ipynb` copies the baseline and adds 1,400 joint updates from its saved `joint-01400` checkpoint. It preserves Adam moments, LR 0.0002, intermediate supervision, image-cycle loss, and 0.5 × teacher-input losses. The copy uses `output/radiance-cycle-v2/`; the original notebook and checkpoint are preserved. When local baseline tensors exist they are copied; a fresh clone runs the copied baseline recipe before continuation.

`continue_joint(data, config, checkpoint, directory, steps=1400)` accepts a joint checkpoint directory and writes `post_joint-NNNNN` stage exports, training states, previews, and intermediates to a separate directory. `source.json` records the source checkpoint, source step, additional steps, and saved learning rates. Post-joint step numbers count additional updates. The notebook saves and displays before/after measurements, including physical novel-camera foreground PSNR (Higher is better) and independent entry-point embedding cosine. Change the output directory or set `RETRAIN=True` after changing settings.

The **same v2 notebook**, sections 7–8, also tests adding only `apple` to make four objects. `build_dataset(..., extra_objects=('apple',))` opts into that asset; the default remains the original three. Install the radiance requirements (including `usd-core`) and run `PYTHONPATH=notebooks .venv/bin/python -m radiance_cycle.fetch_assets` once to fetch or verify the pinned apple. The manifest contains its source, SHA-256, license, and attribution. USD meshes retain authored material/display colors and explicit up-axis mapping; unsupported or missing colors are rejected.

The four-object run uses `output/radiance-cycle-v2-four-objects/` and repeats the same 2,400 direct, 600 independent, 1,400 joint, and 1,400 post-joint steps from scratch. It retains the three-object outputs above it, checks that the original targets match, and saves `three-vs-four.json` with per-object differences. No separate four-object notebook is needed.

## Architecture and explicit step controls

The v2 notebook generates [model details](../neural-radiance-cycle-v2-model-details.md) and [JSON counts](../neural-radiance-cycle-v2-model-details.json). The five-stage chain has 1,952,760 trainable parameters (7.449 MiB of FP32 weights); the separate coordinate/text field comparator has 75,236 parameters (0.287 MiB). The report includes every stage's tensor shapes and counts, complete PyTorch module trees, and the distinction between raw weights, optimizer memory, and the external frozen text encoder.

The v2 notebook uses these names:

| Notebook setting | Trained mapping(s) |
|---|---|
| `COORD_TEXT_TO_FIELD_STEPS` | Separate XYZ + embedding → field comparator |
| `EACH_STAGE_PRETRAIN_STEPS` | All five stages, each using clean teacher inputs: embedding→image, image→six views, six views→field, field→image, image→embedding |
| `FULL_CHAIN_FINETUNE_STEPS` | All five in one differentiable embedding→image→six views→field→image→embedding chain, retaining teacher-input losses |
| `EXTRA_FULL_CHAIN_STEPS` | Additional full-chain updates using the same saved Adam state |

There is no single image→field module. The route is image→six views→field. Each pretraining step updates all five stages, so the count applies to each stage rather than being divided among them. Trainer keyword arguments `teacher_steps` and `joint_steps` are retained for compatibility and receive the explicitly named notebook values.

Section 10 reruns four objects with +25% over the current settings: 3,000 coordinate-field steps and 1,750 steps in each of the three chain-training phases. Current pretraining settings had been changed to 1,400 before this request; the previous executed reference used 600. The notebook records both schedules rather than describing the saved-reference comparison as a uniform 25% increase. Historical sections retain their completed 2,400/600/1,400/1,400 recipe via `REFERENCE_SCHEDULE`; the longer run uses a separate directory whose name includes all four step counts, plus a manifest and dataset hash.

## Wider capacity experiment

Sections 12–13 of the same v2 notebook widen feature width from 32 to 48 while retaining 8 tokens, 4 attention heads, 2 blocks, GELU, the same four-object targets, and the completed 3,000/1,750/1,750/1,750 update schedule. The activation ablation is deferred. The chain grows from 1,952,760 to 2,976,040 trainable parameters (+52.4%; 7.449 → 11.353 MiB of FP32 weights). Including the separately fitted coordinate-field comparator, trainable parameters grow from 2,027,996 to 3,075,132 (+51.6%). The external frozen text encoder stays fixed and is excluded from these counts.

Wider tensors, manifests, metrics, and previews are isolated under `output/radiance-cycle-v2-four-objects-width48-steps-3000-1750-1750-1750/`. [Shared model details](../neural-radiance-cycle-v2-model-details.html) include both model sizes, their full layer reports, and exact per-stage counts in the existing report files. Comparisons use the saved width-32 model from the same schedule, preserving the reference runs.

Besides PSNR (Higher is better), `experiment.py` measures RGB residual RMSE (Lower is better) and residual first-difference RMS (Lower is better) in target-defined foreground and background regions. The latter is sensitive to high-frequency residuals, with region-crossing edges excluded. It also responds to misplaced details or geometry, so it is not a pure stochastic-noise estimate. The notebook embeds a fixed-scale side-by-side preview with 4× absolute text→image residuals and physical novel-camera renders. JSON files retain per-object diagnostics for both widths.

The executed width-48 run reduces mean background residual first-difference RMS (Lower is better) by 27.3% for text→image and 15.4% for the learned final image. Physical novel-camera foreground residual first-difference RMS (Lower is better) decreases 5.1%. Mean learned final-image PSNR (Higher is better) improves 2.04 dB (Higher is better), while physical foreground PSNR (Higher is better) improves 0.40 dB (Higher is better). Images are cleaner, but physical fields remain mottled; the streetlamp's physical foreground score regresses slightly. These are one-seed fitting results at the same update budget.
