# Archived radiance-cycle branch

The six-object text→image→six views→field→image→embedding experiments remain visibly distorted, despite the physical-render loss improving PSNR. The van is not a convincing reconstruction. This branch is archived rather than treated as the active baseline. Skip-connection experiments were not implemented.

- [Saved report](../../pages/graveyard/neural-radiance-cycle.html)
- [Notebook](neural-radiance-cycle.ipynb), source-only; saved outputs are preserved in the HTML report above. Module imports point to this archived package.
- [Observations](observations.md), with all A–G comparisons and limitations.
- `radiance_cycle/`, `tests/`, and `requirements.txt` preserve the implementation. Repository-root lookup is adapted to the archived location; model/training logic is unchanged.
- `checkpoints.json` records existing artifact locations under `output/`; every trained phase/final model remains on disk. No history is rewritten.

The notebook defaults to cached artifacts with retraining disabled. Its fields are view-independent 32³ RGBA grids; learned image fidelity does not establish useful geometry. This archive includes the six-object dataset additions and training/loss experiments. The earlier three-object baselines remain separate.

Active restart selected by the user: [option 2, original three-object radiance cycle](../../notebooks/neural-radiance-cycle.ipynb). Keep that baseline fixed for a commit before adding objects. Archived experiment report writers target this archive's observations; they do not replace the active baseline notes.

## Files kept in Git

`results/` contains only the 20 figures and metric files linked from the observations. The full local run directories under `output/radiance-cycle-*/` are ignored, including duplicate HTML exports and cached previews. The original three-object baseline under `output/radiance-cycle/` stays tracked as before. The source notebook and the readable saved HTML page are intentionally retained. Checkpoints remain on disk and ignored.

The archived notebook has its generated cell outputs cleared to avoid committing a second copy of the report images. The active three-object notebook keeps its original saved outputs unchanged.
