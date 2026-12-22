# 3D latent experiment process

Train the voxel and image-to-voxel stages on the same held-out split. Compare opacity IoU, RGB error and novel-view silhouette IoU against the baseline. Record changes separately.

Use the reusable experiment, baseline, latest.html and append-only log in ../data/3d-latents. Promote only after evaluating the comparison. Preserve datasets, historical recipes and scores.

Run the current recipe with 000020.py, using --accept only after verification.
