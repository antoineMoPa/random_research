"""Calibrate soft silhouette carving from independent candidate novel-view images."""

import argparse
from itertools import product
import json
import math
from statistics import mean

import torch
from torch import nn
from torch.nn import functional as F

from novel_view import OUT, load_parent, update, append, write_json, pipeline
from novel_view_fusion import CAMERA_SET, load_generator, generate, evaluation_examples
from rolling_orbit import CAMERAS, orbit_scores, source_image, fresh_examples
from opacity_calibration import held_out_examples
from latent_noise_probe import geometry
import seen_comparison

SETTINGS = tuple(
    product((0, 1, 2, 4), (0.25, 0.5, 1.0, 2.0), ("min", "second", "mean"))
)


class CandidateCarving(nn.Module):
    def __init__(self, radius, strength, reduction):
        super().__init__()
        self.radius = radius
        self.strength = strength
        self.reduction = reduction
        xyz = torch.stack(
            torch.meshgrid(*[torch.linspace(-1, 1, 64)] * 3, indexing="ij"), -1
        )
        grids = []
        for yaw, pitch in CAMERA_SET:
            a, p = math.radians(yaw), math.radians(pitch)
            right = xyz.new_tensor([math.cos(a), 0, -math.sin(a)])
            up = xyz.new_tensor(
                [-math.sin(a) * math.sin(p), math.cos(p), -math.cos(a) * math.sin(p)]
            )
            grids.append(
                torch.stack((xyz @ right, xyz @ up), -1).reshape(-1, 1, 2) / 1.08
            )
        self.register_buffer("grids", torch.stack(grids), persistent=False)

    def project(self, images, radius=None):
        radius = self.radius if radius is None else radius
        batch = len(images)
        alpha = images[..., 3].flatten(0, 1)[:, None]
        if radius:
            alpha = F.max_pool2d(alpha, 2 * radius + 1, stride=1, padding=radius)
        return F.grid_sample(
            alpha, self.grids.repeat(batch, 1, 1, 1), align_corners=False
        ).reshape(batch, len(CAMERA_SET), 64, 64, 64)

    @staticmethod
    def combine(field, projected, strength, reduction):
        if reduction == "min":
            confidence = projected.amin(1)
        elif reduction == "second":
            confidence = projected.kthvalue(2, dim=1).values
        else:
            confidence = projected.mean(1)
        # Penalize occupancy only where generated silhouettes predict background.
        penalty = ((0.5 - confidence).clamp_min(0) * 2) * strength
        opacity = (torch.logit(field[..., 3].clamp(1e-5, 1 - 1e-5)) - penalty).sigmoid()
        return torch.cat((field[..., :3], opacity[..., None]), -1)

    def forward(self, field, images):
        return self.combine(field, self.project(images), self.strength, self.reduction)


@torch.inference_mode()
def main(label=None):
    parent, record = load_parent()
    generator = load_generator()
    carving = CandidateCarving(0, 0, "min").cuda()
    rows = []
    for group, name, target, rgb in evaluation_examples(
        "seen", seen_comparison.examples
    ):
        target = target[None].cuda()
        source = source_image(target, rgb, "cuda")
        field = parent.image_field(source)
        images = generate(generator, source, CAMERA_SET, rgb=True)
        projections = {r: carving.project(images, r) for r in (0, 1, 2, 4)}
        baseline = geometry(field, target)
        metrics = {
            str(s): geometry(
                carving.combine(field, projections[s[0]], s[1], s[2]), target
            )
            for s in SETTINGS
        }
        rows.append(dict(name=name, baseline=baseline, settings=metrics))
        print("Calibration", name, flush=True)
    average = lambda data, key, metric: mean(
        row["settings"][str(key)][metric] for row in data
    )
    baseline_recall = mean(row["baseline"]["recall"] for row in rows)
    valid = [
        s for s in SETTINGS if average(rows, s, "recall") >= 0.95 * baseline_recall
    ]
    selected = max(valid, key=lambda s: average(rows, s, "iou"))
    print("Selected", selected, flush=True)
    result = dict(
        parent=record["checkpoint_sha256"],
        generator=pipeline.training.digest(OUT / "generator.pt"),
        selected=selected,
        seen=rows,
        cohorts={},
    )
    carving = CandidateCarving(*selected).cuda()
    for cohort, factory in (("held_out", held_out_examples), ("fresh", fresh_examples)):
        rows = []
        for group, name, target, rgb in evaluation_examples(cohort, factory):
            target = target[None].cuda()
            source = source_image(target, rgb, "cuda")
            field = parent.image_field(source)
            images = generate(generator, source, CAMERA_SET, rgb=True)
            references = [
                pipeline.render_field(
                    target, *cam, side=40, steps=48, return_alpha=True
                )
                for cam in CAMERAS
            ]
            metrics = {
                key: orbit_scores(value, target, references)
                for key, value in [
                    ("baseline", field),
                    ("carve", carving(field, images)),
                ]
            }
            rows.append(dict(name=name, scores=metrics))
        summary = {
            key: {
                metric: mean(r["scores"][key][metric] for r in rows)
                for metric in (
                    "iou",
                    "precision",
                    "recall",
                    "orbit_iou",
                    "worst_views_iou",
                )
            }
            for key in ("baseline", "carve")
        }
        result["cohorts"][cohort] = dict(summary=summary, rows=rows)
        print(cohort, summary, flush=True)
    score_file = f"{label}-carving-scores.json" if label else "carving-scores.json"
    write_json(OUT / score_file, result)
    write_json(
        OUT / "carving-recipe.json",
        dict(generator=result["generator"], selected=selected),
    )
    held = result["cohorts"]["held_out"]["summary"]
    fresh = result["cohorts"]["fresh"]["summary"]
    body = f"Seen-selected radius {selected[0]}, strength {selected[1]}, {selected[2]} view consensus. Held-out voxel IoU {held['baseline']['iou']:.1%} → {held['carve']['iou']:.1%}; fresh {fresh['baseline']['iou']:.1%} → {fresh['carve']['iou']:.1%}. <a href='../../radiance-fields-experiments/data/experiment/novel-view/{score_file}'>Scores</a>."
    update("Candidate-image silhouette carving", body)
    append(
        dict(
            event="diagnostic",
            description="Novel-view soft silhouette carving",
            checkpoint_sha256=record["checkpoint_sha256"],
            metrics={"image_voxel_iou": held["carve"]["iou"]},
            status=body.split("<a")[0],
            evidence=result,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label")
    a = p.parse_args()
    torch.set_num_threads(2)
    main(a.label)
