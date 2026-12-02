# Modular radiance-field experiment

Open `../neural-radiance-cycle.ipynb` with the project’s Python environment and Run All, or run from the repository root:

```sh
.venv/bin/python -m pip install -r graveyard/radiance-cycle-six-objects/requirements.txt
PYTHONPATH=graveyard/radiance-cycle-six-objects .venv/bin/python -m radiance_cycle.fetch_assets
PYTHONPATH=graveyard/radiance-cycle-six-objects MPLBACKEND=Agg .venv/bin/python -m radiance_cycle.run
PYTHONPATH=graveyard/radiance-cycle-six-objects .venv/bin/python -m unittest discover -s notebooks/tests -v
```

The runner uses locally cached MiniLM weights. Add `--allow-download` for a first download. Defaults fit six known objects at 64×64 image resolution and a 32³ field: a separate 2,400-step coordinate baseline and 2,000 full-chain training steps. Increase resolution/steps in the notebook for subsequent experiments. This is a fitting experiment, not an unseen-text generator or a benchmark against other representations.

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

`output/radiance-cycle-six-objects-joint/stages/joint-NNNNN/` contains five self-contained stage files, `training.pt` (config, weights, Adam state, phase/step/history), `intermediates.pt` (all full-chain outputs), and `preview.png`. Reporting saves step 1, each 250 steps, and the final step. Model tensors stay local and are ignored by Git; the notebook embeds the result figures and metrics. Rerunning regenerates checkpoints; copy a run to a new directory before changing its configuration.

```python
from radiance_cycle.core import load_module
folder = 'output/radiance-cycle-restored/stages/joint-02000/'
text_to_image = load_module(folder + 'text_to_image.pt')
image_to_text = load_module(folder + 'image_to_text.pt')
field_to_image = load_module(folder + 'field_to_image.pt')
image = text_to_image(embedding)                 # only this module is needed
vector = image_to_text(image)
model_vector = image_to_text(field_to_image(field))
```

`Cycle.run(value, start='multiview_to_field', end='image_to_text')` also runs any contiguous subset. There is no tokenizer or language decoder at the output: “text” always means the current embedding. A pretrained replacement needs an explicit adapter matching this contract.

This notebook runs independently of other notebooks: it builds targets from local mesh assets and frozen text embeddings, trains its own stages, and exports its own results. The notebook reuses saved artifacts by default and checks tensor configuration compatibility. Set `RETRAIN=True` or choose a fresh `ARTIFACTS` directory after changing training code, targets, or hyperparameters. The CLI always starts a fresh run. Intermediate checkpoints include optimizer state for inspection or manual continuation; the runner has no automatic resume option.

The current notebook retains the original six-object schedule and adds the physical-render loss described below: 600 independent teacher-input steps at LR 0.002, then restart Adam at LR 0.0002 for 1,400 connected joint steps. During joint training, an additional 0.5 × clean teacher-input loss preserves independent entry points. All five stages update jointly through predicted intermediates. Foreground balancing for the learned image stages and contrastive matching are disabled, and cycle weight is 1. The frozen MiniLM encoder remains outside the learned chain. Existing trainer callers keep their defaults: no optimizer restart or auxiliary teacher loss unless explicitly requested.

Stage export and subset inference remain available after joint training. Feeding clean external images/fields into an exported stage can differ from its predicted training inputs; the report includes standalone image→embedding and field→embedding measurements.

Each face of the six-view target is 64×64 (the full grid is 192×128). Training uses 640,000 surface samples per object. Saved HTML results are linked from the homepage’s Notebooks section.

## Dataset additions

The six-object dataset retains the original car, bench, and streetlamp and adds a bench vise, apple, and espresso machine from the local Sand3D collection. `assets.json` pins the exact three USD sources, SHA-256 hashes, source titles, short experiment-authored descriptions, source URLs, CC BY 4.0 licenses, and attribution. `fetch_assets` downloads only these files into ignored `data/` paths; existing matching files are verified and reused. There is no dependency on the other task’s uncommitted acquisition scripts.

The USD adapter preserves world transforms, authored PreviewSurface or display colors, material opacity, material subsets, and face-corner color boundaries, then explicitly maps the stage’s up axis to Y-up. Mesh-derived image targets and the radiance shell use the same adapter. Missing or unsupported source appearance is rejected. The existing downloaded 128-resolution NPZ grids stay intact; this experiment builds its own 32³ radiance targets from the original source surfaces so image and field targets agree.

The current six-object full-chain artifacts are in `output/radiance-cycle-six-objects-joint/`. Prior staged six-object results remain in `output/radiance-cycle-six-objects/`, and the original three-object run remains in `output/radiance-cycle/`. Neither prior run initializes the chain. The rerun reuses identical saved target tensors and the separate coordinate baseline to focus on the chain's training schedule; the notebook still builds them itself if absent. Both six-object schedules use 2,000 optimizer updates in total, but the learning-rate schedule and routing differ. The direct baseline uses 64 points per object and balances surface sampling within each object, fixing the parity bug for even object counts.

## Sequential loss/token experiments

Run `PYTHONPATH=graveyard/radiance-cycle-six-objects MPLBACKEND=Agg .venv/bin/python -m radiance_cycle.ablate` to compare the latest saved user baseline with three cumulative changes: cycle weight 0.1, then 64×64 token features, then foreground-balanced supervised image losses. Runs execute sequentially from fresh weights with the baseline's step count and Adam learning rate. Results and per-object measurements are written beside the notebook in `neural-radiance-cycle-observations.md`; raw artifacts are under `output/radiance-cycle-ablation/`.

The trainer accepts `cycle_weight`, `foreground_balanced`, and `checkpoint_every` explicitly. Their defaults preserve previous behavior. Image-cycle losses in scalar histories remain raw; the objective applies `cycle_weight` when summing losses. Foreground balancing affects the first image, six-view grid, and final supervised image losses, using equal foreground/background influence within each object. Standard evaluation PSNR and cosine definitions remain the same across experiments. Logging and checkpoint intervals can differ; the experiment runner saves the first/final snapshots while retaining all scalar reports to limit disk use.

## Sampled object-contrastive experiment

`PYTHONPATH=graveyard/radiance-cycle-six-objects MPLBACKEND=Agg .venv/bin/python -m radiance_cycle.contrast_experiment` compares one object-contrastive addition against saved run C. It samples three distinct other-asset targets per prediction, excludes repeated views of the same asset from negatives, and compares fixed pooled image/field features. No learned identity classifier or full-dataset pair matrix is needed. Full-resolution reconstruction losses remain active; the extra matching objective has weight 0.01 and temperature 0.01. Its image and field feature maps remain differentiable without adding normalization functions or layers.

The loss operates on the current batch with at most `B × (1 + K)` scores per stage; this six-object experiment retains the existing full batch for a controlled comparison. A large-dataset training loader would supply smaller shuffled batches. `contrastive_weight=0` preserves the existing trainer behavior. `contrastive_negatives` and `contrastive_temperature` are explicit trainer options. The experiment uses the same 8,000 steps and learning rate as C and saves under `output/radiance-cycle-object-contrastive/`. The matched stage-pretraining experiment is described below.

## Stage pretraining followed by joint fine-tuning

The trainer supports `pretrain_steps` again. It is included in the total `steps` count: `steps=8000, pretrain_steps=4000` means 4,000 independent teacher-input updates followed by 4,000 joint updates, not 12,000 updates. `pretrain_steps=0` keeps joint-from-start behavior for existing callers. The CLI exposes `--pretrain-steps` as well.

During pretraining each transition consumes its ground-truth input and learns its own target. The image-cycle term is disabled to keep those fits independent. Foreground balancing and sampled object matching can remain active. During fine-tuning, every stage consumes the preceding prediction, the image-cycle term returns, and all stages update jointly. The weights and Adam state continue across the boundary without reinitialization.

Run the matched experiment with `PYTHONPATH=graveyard/radiance-cycle-six-objects MPLBACKEND=Agg .venv/bin/python -m radiance_cycle.pretrain_experiment`. It uses D's model and loss settings at 2e-5, with the same 8,000 total updates, and saves under `output/radiance-cycle-pretrained/`. The report evaluates independent teacher-input fits, the assembled model before its first joint update, and the final fine-tuned chain. Model snapshots still show full-chain inference; they do not silently substitute teacher inputs in the saved previews.

## Restore the original six-object recipe

`PYTHONPATH=graveyard/radiance-cycle-six-objects MPLBACKEND=Agg .venv/bin/python -m radiance_cycle.restore_experiment` fits fresh weights under `output/radiance-cycle-restored/`, compares the original checkpoint and recent E run, and appends results beside the notebook. It refuses to overwrite an existing run; change its output directory before another run. Cached target tensors are checked for exact equality with E. The direct coordinate baseline is reused only for diagnostics.

The baseline F notebook configuration uses (`RETRAIN=False`): 8 tokens of width 32, 64×64 images, 32³ fields. Its explicit controls are `LEARNING_RATE=0.002`, `JOINT_LEARNING_RATE=0.0002`, `PRETRAIN_STEPS=600`, `TRAIN_STEPS=2000`, `RESET_JOINT_OPTIMIZER=True`, and `JOINT_TEACHER_WEIGHT=0.5`. The corresponding trainer options are `joint_lr`, `reset_joint_optimizer`, and `joint_teacher_weight`; the general CLI still uses its own documented defaults. `pretrain-00600` and `joint-02000` preserve independent exports. Recent E and all earlier final checkpoints remain separate. See the adjacent observations for measured comparisons; restoring multiple settings together does not isolate individual causes.

F reproduces the original model with zero weight difference: final-image PSNR 24.59 dB (E: 20.64), first-image 27.14 dB (E: 17.84), physical novel-camera 17.05 dB (E: 17.34). Standalone clean-field renderer recovers to 27.68 dB, and clean-image embedding cosine to 0.9795. All six final images improve, while physical rendering remains imperfect. F remains the restored baseline for subsequent single-setting experiments.

## Physical render supervision

`PYTHONPATH=graveyard/radiance-cycle-six-objects MPLBACKEND=Agg .venv/bin/python -m radiance_cycle.render_experiment` adds a physical render objective to the original F recipe from fresh weights. It retains every voxel/stage loss and phase setting. `physical_weight=1.0`, `physical_steps=64`, and `physical_foreground_balanced=True` compare a physically rendered predicted field against the corresponding 64×64 mesh cube-face image, giving equal foreground/background influence within each object. One camera per update cycles through all six `FACES`; only those cameras enter training. Three novel evaluation cameras remain excluded.

The physical term is active during independent field-stage pretraining, during connected joint fitting, and inside the existing 0.5-weight clean-input auxiliary pass. Gradients through the connected term reach the first three stages without passing through the learned field→image decoder. `physical_weight=0` retains previous behavior and skips render work. Camera/tile alignment and gradient connectivity have regression coverage.

Artifacts are isolated under `output/radiance-cycle-render-supervised/`: pretraining/final stage exports, metrics, F/G comparison, and a six-camera van comparison. The runner refuses to overwrite a run. Cube-face PSNR measures supervised cameras, while novel-camera metrics test view consistency on the same known objects. Target meshes and the view-independent 32³ field do not have identical representational capacity. The extra foreground balancing belongs to this new objective; existing F image losses stay unchanged.

The notebook now defaults to cached G results with `PHYSICAL_WEIGHT=1.0`, `PHYSICAL_STEPS=64`, and `PHYSICAL_FOREGROUND_BALANCED=True`. Mean novel-camera physical PSNR improves 17.05→20.16 dB, and the van improves 15.61→17.00 dB. The van remains visibly distorted, its empty-space opacity increases slightly, and its learned last-image PSNR decreases slightly. See the four-row van comparison (mesh, rendered voxel target, F, G); the objective helps render fidelity without solving shape reconstruction.
