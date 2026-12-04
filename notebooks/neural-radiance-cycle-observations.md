# Restored three-object baseline — option 2

Active notebook: [neural-radiance-cycle.ipynb](neural-radiance-cycle.ipynb). This is the original saved three-object radiance cycle; no training was rerun to restore it.

- Objects: van, bench, streetlamp. No Sand3D additions.
- 64×64 images, 32³ fields, 8 tokens × 32 features, 4 heads, 2 blocks.
- 600 independent steps at LR 0.002; restart Adam for 1,400 joint steps at LR 0.0002.
- Joint training retains 0.5 × clean teacher-input losses; original voxel/image/embedding/cycle supervision.
- No contrastive or physical-render training loss; no foreground-balanced image loss; no new skip connections.
- Saved checkpoint: `output/radiance-cycle/stages/joint-01400/`.
- Mean learned final-image PSNR: 33.73 dB. Physical field renders remain a known weakness.

**Freeze this state for a commit.** The user will commit the good state before experimenting with more objects. Adding objects is a plausible contributor to degradation, not an isolated causal result. Do not expand the dataset as part of this restoration.

The six-object A–G branch, implementation, requirements, tests, observations, and artifact manifest are preserved under [graveyard/radiance-cycle-six-objects](../graveyard/radiance-cycle-six-objects/observations.md), with a [saved report](../pages/graveyard/neural-radiance-cycle.html). Trained checkpoint files remain at their existing local paths.

[Numbered baseline comparison](../pages/experiments/baseline-options.html), using cached previews only.
