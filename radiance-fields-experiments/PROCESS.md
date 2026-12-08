# Radiance experiment process

1. Copy the latest accepted experiment to the next six-digit notebook. Start from its checkpoint and dataset.
2. Change the requested axis. Preserve unaffected targets. Reuse compatible weights when widening.
3. Train within the time limit. Evaluate the same views and canonical and held-out prompts.
4. Pass if each prompt group's mean physical-render foreground RGB RMSE is **≤1.15×** [Experiment 10's frozen mean](data/object-sweep-5/30/baseline.json) of **0.13858**. Report the change from the parent separately.
5. Save the recipe, checkpoint, scores, and `standard_report_format` HTML. The `prompt_set` in provenance points to the shared snapshot relative to `data/`.
6. Set `quality_accepted` and refresh the local viewer only on a pass. Repeat from the latest accepted checkpoint.

- After each experiment, remove old `intermediates.pt` files and caches duplicating published viewer weights. Keep datasets and reports.
- Delete older checkpoints after each experiment. Keep the latest accepted checkpoint and the best on shared quality-gate entries.

Train on host CUDA with [run_radiance_gpu.sh](../scripts/run_radiance_gpu.sh).

To deploy an accepted model, run `.venv/bin/python radiance-fields-experiments/model-viewer/export.py --publish`.
Stage the printed `.bin` path with `git add --force` and stage `radiance-fields-experiments/model-viewer/published/weights.json` with it.

Note to agents: don't edit this file unless explicitly told.
