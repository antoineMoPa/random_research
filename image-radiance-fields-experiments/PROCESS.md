# Image-to-field experiment process

1. Copy the latest accepted experiment to the reusable experiment. Use its recipe and dataset. For a continuation, start from a compatible retained checkpoint.
2. Grow the dataset and model in small increments. Preserve unaffected targets. Reuse compatible weights when widening.
3. Train within the time limit. Evaluate the same views and separate, unseen validation objects.
4. Pass if unseen-object novel-view silhouette IoU improves without materially worsening foreground RGB error. Report the change from the parent separately.
5. Save the recipe, checkpoint, scores, and `standard_report_format` HTML. Record the training and validation object snapshots.
6. Set `quality_accepted` only on a pass.

- After each experiment, remove old `intermediates.pt` files and caches. Keep datasets.

## Retention

Keep the experiment, accepted baseline, latest.html and append-only log. Replace the baseline on acceptance. Preserve shared datasets, historical recipes and scores.

Train on host CUDA with `python image-radiance-fields-experiments/experiment.py`.

Note to agents: don't edit this file unless explicitly told.
