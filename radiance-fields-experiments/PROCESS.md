# Radiance experiment process

1. Copy the latest accepted experiment to the reusable [experiment](rolling_experiment.py). Use its recipe and dataset. For a continuation, start from a compatible retained checkpoint.
2. Change the requested axis. Preserve unaffected targets. Reuse compatible weights when widening.
3. Train within the time limit. Evaluate the same views and canonical and held-out prompts.
4. Report the change from the parent separately.
5. Save the recipe, checkpoint, scores, and `standard_report_format` [HTML](data/latest.html). The `prompt_set` in provenance points to the shared snapshot relative to `data/`.
6. Set `quality_accepted` and refresh the local viewer only on a pass.

- Refresh `data/latest.html` (baseline visuals, architecture) and `update.html` (brief SOTA, active experiment) after experiments and periodically during training.
- After each experiment, remove old `intermediates.pt` files and caches duplicating published viewer weights. Keep datasets.

Keep only the experiment and baseline; append results to one log, replacing the baseline on acceptance.

## Retention (historical numbered experiments)

After verifying experiment N, prune local training checkpoints older than N−1. Preserve datasets, recipes, scores and teacher assets. Keep only the accepted viewer binary.

After verifying experiment N, delete report images from N−4 and earlier. Preserve scores, provenance and datasets.

Train on host CUDA with [run_radiance_gpu.sh](../scripts/run_radiance_gpu.sh).

To deploy an accepted model, run `.venv/bin/python radiance-fields-experiments/model-viewer/export.py --publish`.

Note to agents: don't edit this file unless explicitly told.
