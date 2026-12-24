"""Rotate independent candidate-image voxel reconstructions into the source world frame."""

import argparse
import math
from itertools import product
from statistics import mean

import torch
from torch import nn
from torch.nn import functional as F

from novel_view import OUT, load_parent, pipeline, update, append, write_json
from novel_view_fusion import CAMERA_SET, load_generator, generate, evaluation_examples
from rolling_orbit import CAMERAS, orbit_scores, source_image, fresh_examples
from latent_noise_probe import geometry
from opacity_calibration import held_out_examples
import seen_comparison

NEAR = ((94, 35.264), (184, 35.264), (139, 0), (139, 65))
CAMERAS_ALL = NEAR + CAMERA_SET
SETTINGS = tuple(
    product(("near", "axes", "all"), ("mean", "median", "max"), (0.125, 0.25, 0.5))
)


def basis(camera, device="cpu"):
    a, p = map(math.radians, camera)
    return torch.tensor(
        [
            [math.cos(a), -math.sin(a) * math.sin(p), -math.sin(a) * math.cos(p)],
            [0.0, math.cos(p), -math.sin(p)],
            [-math.sin(a), -math.cos(a) * math.sin(p), -math.cos(a) * math.cos(p)],
        ],
        device=device,
    )


class CandidateEnsemble(nn.Module):
    def __init__(self):
        super().__init__()
        xyz = torch.stack(
            torch.meshgrid(*[torch.linspace(-1, 1, 64)] * 3, indexing="ij"), -1
        )
        canonical = basis(pipeline.ISO)
        grids = []
        for camera in CAMERAS_ALL:
            # The parent reconstructs each candidate as if viewed from ISO.
            # Sample that canonical field at the corresponding rotated world point.
            transform = canonical @ basis(camera).T
            grids.append((xyz @ transform.T)[..., [2, 1, 0]])
        self.register_buffer("grids", torch.stack(grids), persistent=False)

    def reconstruct(self, parent, generator, source):
        baseline = parent.image_field(source)
        images = generate(generator, source, CAMERAS_ALL, rgb=True)[..., :3]
        images = pipeline.quantize(images).float() / 255
        bg = images.new_tensor(pipeline.BACKGROUND)
        images = torch.where(
            (pipeline.quantize(images) == pipeline.quantize(bg)).all(-1, keepdim=True),
            bg,
            images,
        )
        batch = len(source)
        # Bound the frozen decoder batch and transform one camera at a time.
        rotated = []
        for index in range(len(CAMERAS_ALL)):
            field = parent.image_field(images[:, index])
            alpha = field[..., 3:]
            mass = torch.cat((field[..., :3] * alpha, alpha), -1).movedim(-1, 1)
            aligned = F.grid_sample(
                mass,
                self.grids[index : index + 1].expand(batch, -1, -1, -1, -1),
                align_corners=True,
            ).movedim(1, -1)
            rotated.append(aligned)
        return baseline, torch.stack(rotated, 1)

    @staticmethod
    def combine(baseline, rotated, scope, reduction, strength, logit=False):
        if scope == "near":
            rotated = rotated[:, : len(NEAR)]
        elif scope == "axes":
            rotated = rotated[:, len(NEAR) :]
        alpha = rotated[..., 3]
        if reduction == "median":
            occupancy = alpha.median(dim=1).values
        elif reduction == "max":
            occupancy = alpha.amax(dim=1)
        else:
            occupancy = alpha.mean(dim=1)
        color = rotated[..., :3].sum(1) / alpha.sum(1)[..., None].clamp_min(1e-5)
        if logit:
            base_logit = torch.logit(baseline[..., 3].clamp(1e-5, 1 - 1e-5))
            candidate_logit = torch.logit(occupancy.clamp(1e-5, 1 - 1e-5))
            new_alpha = (
                base_logit + strength * (candidate_logit - base_logit).tanh()
            ).sigmoid()
            rgb = baseline[..., :3].lerp(color, strength * occupancy[..., None])
            return torch.cat((rgb, new_alpha[..., None]), -1)
        new_alpha = baseline[..., 3].lerp(occupancy, strength)
        new_mass = (baseline[..., :3] * baseline[..., 3:]).lerp(
            color * occupancy[..., None], strength
        )
        rgb = (new_mass / new_alpha[..., None].clamp_min(1e-5)).clamp(0, 1)
        return torch.cat((rgb, new_alpha[..., None]), -1)


@torch.inference_mode()
def main(label=None, logit=False):
    parent, record = load_parent()
    generator = load_generator()
    ensemble = CandidateEnsemble().cuda()
    settings = (
        tuple(
            product(
                ("near", "axes", "all"), ("mean", "median", "max"), (0.25, 0.5, 1.0)
            )
        )
        if logit
        else SETTINGS
    )
    seen = []
    for group, name, target, rgb in evaluation_examples(
        "seen", seen_comparison.examples
    ):
        target = target[None].cuda()
        source = source_image(target, rgb, "cuda")
        baseline, rotated = ensemble.reconstruct(parent, generator, source)
        scores = {
            str(s): geometry(
                ensemble.combine(baseline, rotated, *s, logit=logit), target
            )
            for s in settings
        }
        seen.append(dict(name=name, baseline=geometry(baseline, target), scores=scores))
        print("calibration", name, flush=True)
    base_iou = mean(row["baseline"]["iou"] for row in seen)
    base_recall = mean(row["baseline"]["recall"] for row in seen)
    valid = [
        s
        for s in settings
        if mean(row["scores"][str(s)]["recall"] for row in seen) >= 0.9 * base_recall
    ]
    selected = (
        max(valid, key=lambda s: mean(row["scores"][str(s)]["iou"] for row in seen))
        if valid
        else ("near", "mean", 0.0)
    )
    print("selected", selected, base_iou, flush=True)
    result = dict(
        parent=record["checkpoint_sha256"],
        generator=pipeline.training.digest(OUT / "generator.pt"),
        selected=selected,
        logit=logit,
        seen=seen,
        cohorts={},
    )
    for cohort, factory in (("held_out", held_out_examples), ("fresh", fresh_examples)):
        rows = []
        for group, name, target, rgb in evaluation_examples(cohort, factory):
            target = target[None].cuda()
            source = source_image(target, rgb, "cuda")
            baseline, rotated = ensemble.reconstruct(parent, generator, source)
            candidate = ensemble.combine(baseline, rotated, *selected, logit=logit)
            references = [
                pipeline.render_field(
                    target, *camera, side=40, steps=48, return_alpha=True
                )
                for camera in CAMERAS
            ]
            scores = {
                key: orbit_scores(field, target, references)
                for key, field in [("baseline", baseline), ("ensemble", candidate)]
            }
            rows.append(dict(name=name, scores=scores))
            print(cohort, name, scores["ensemble"]["iou"], flush=True)
        summary = {
            key: {
                metric: mean(row["scores"][key][metric] for row in rows)
                for metric in (
                    "iou",
                    "precision",
                    "recall",
                    "orbit_iou",
                    "worst_views_iou",
                )
            }
            for key in ("baseline", "ensemble")
        }
        result["cohorts"][cohort] = dict(summary=summary, rows=rows)
    score_file = f"{label}-ensemble-scores.json" if label else "ensemble-scores.json"
    write_json(OUT / score_file, result)
    write_json(
        OUT / "ensemble-recipe.json",
        dict(generator=result["generator"], selected=selected, logit=logit),
    )
    held = result["cohorts"]["held_out"]["summary"]
    fresh = result["cohorts"]["fresh"]["summary"]
    body = f'Rotated candidate voxel fields, {"bounded logit correction" if logit else "linear opacity blending"}, seen-selected {selected[0]} views, {selected[1]} aggregation and {selected[2]:g} blend. Held-out voxel IoU {held["baseline"]["iou"]:.1%} → {held["ensemble"]["iou"]:.1%}, fresh {fresh["baseline"]["iou"]:.1%} → {fresh["ensemble"]["iou"]:.1%}. <a href="../../radiance-fields-experiments/data/experiment/novel-view/{score_file}">Scores</a>.'
    update("Rotate and combine candidate voxel reconstructions", body)
    append(
        dict(
            event="diagnostic",
            description="Novel-view rotated candidate reconstruction ensemble",
            checkpoint_sha256=record["checkpoint_sha256"],
            status=body.split("<a")[0],
            metrics={"image_voxel_iou": held["ensemble"]["iou"]},
            evidence=result,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label")
    p.add_argument("--logit", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    main(a.label, a.logit)
