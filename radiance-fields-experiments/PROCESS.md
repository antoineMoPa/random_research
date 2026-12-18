# Radiance experiment process

1. Copy the latest accepted experiment to the next six-digit notebook. Use its recipe and dataset. For a continuation, start from a compatible retained checkpoint.
2. Change the requested axis. Preserve unaffected targets. Reuse compatible weights when widening.
3. Train within the time limit. Evaluate the same views and canonical and held-out prompts.
4. Pass if each prompt group's mean physical-render foreground RGB RMSE is **≤1.15×** [Experiment 10's frozen mean](data/object-sweep-5/30/baseline.json) of **0.13858**. Report the change from the parent separately.
5. Save the recipe, checkpoint, scores, and `standard_report_format` HTML. The `prompt_set` in provenance points to the shared snapshot relative to `data/`.
6. Set `quality_accepted` and refresh the local viewer only on a pass.

- After each experiment, remove old `intermediates.pt` files and caches duplicating published viewer weights. Keep datasets and reports.

## Retention

After verifying experiment N, prune local training checkpoints older than N−1. Preserve datasets, recipes, scores, reports, and published viewer weights.

After verifying experiment N, delete report images from N−4 and earlier. Preserve HTML, scores, provenance, datasets, and viewer weights.

Train on host CUDA with [run_radiance_gpu.sh](../scripts/run_radiance_gpu.sh).

To deploy an accepted model, run `.venv/bin/python radiance-fields-experiments/model-viewer/export.py --publish`.
Stage the printed `.bin` path with `git add --force` and stage `radiance-fields-experiments/model-viewer/published/weights.json` with it.

Note to agents: don't edit this file unless explicitly told.
