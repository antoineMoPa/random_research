"""Matched surface, view and color tests for image-to-voxel experiments."""

import json
from statistics import mean

import torch
from torch import nn
from torch.nn import functional as F

from compact_cell_detail import load_cell_model
from compact_geometry import (
    SEED,
    evaluation_examples,
    held_out_examples,
    fresh_examples,
    source_image,
    write_html,
)
from precision.harmonics import Appearance, encode
from compact_local_detail import (
    DETAIL,
    geometry_models,
    image_detail,
    pattern_field,
    pipeline,
    render_rgba,
    embed_rows,
)
from precision.report import ANGLES

RUN = DETAIL / "precision"
RUN.mkdir(parents=True, exist_ok=True)
TEST = ANGLES + ((20, 72), (120, -60), (315, 16), (210, 37))


def thin_mask(target):
    """Flat patches with high in-plane support and low cross-plane occupancy."""
    a = (target[..., 3] >= 0.5).float()[:, None]
    thin = torch.zeros_like(a, dtype=torch.bool)
    for axis in range(3):
        plane = [5, 5, 5]
        plane[axis] = 1
        line = [1, 1, 1]
        line[axis] = 5

        def pool(kernel):
            return F.avg_pool3d(a, kernel, 1, [i // 2 for i in kernel])

        thin |= (pool(plane) >= 0.6) & (pool(line) <= 0.41)
    return (thin & (a > 0))[:, 0]


def cases():
    for group in ("held_out", "fresh", "striped", "checked"):
        held = group == "held_out"
        examples = evaluation_examples(
            "held_out" if held else "fresh", held_out_examples if held else fresh_examples
        )
        for i, (_, name, field, rgb) in enumerate(examples):
            target = field[None].cuda()
            if group in ("striped", "checked"):
                check = group == "checked"
                target = pattern_field(target, SEED + (950000 if check else 900000) + i, checker=check)
                source = pipeline.render_field(target, *pipeline.ISO, side=64, alpha_aware=True)
            else:
                source = source_image(target, rgb, "cuda")
            for count in (1, 3):
                cameras = (pipeline.ISO,) if count == 1 else (pipeline.ISO, (0, 0), (90, 0))
                images = torch.stack(
                    [source, *[pipeline.render_field(target, *a, side=64) for a in cameras[1:]]], 1
                )
                yield group, name, target, images, cameras


def geometry(field, target, thin):
    a, b = field[..., 3] >= 0.5, target[..., 3] >= 0.5
    return dict(
        iou=float((a & b).sum() / (a | b).sum().clamp_min(1)),
        precision=float((a & b).sum() / a.sum().clamp_min(1)),
        recall=float((a & b).sum() / b.sum().clamp_min(1)),
        thin=int(thin.sum()),
        hit=int((a & thin).sum()),
        near=int(((F.max_pool3d(a.float()[:, None], 3, 1, 1)[:, 0] > 0.5) & thin).sum()),
    )


def metrics(pred, refs):
    vals = []
    for p, t in zip(pred, refs, strict=True):
        _, rgb, _, detail = image_detail(p[..., :3], p[..., 3], t[..., :3], t[..., 3])
        a, b = p[..., 3] >= 0.5, t[..., 3] >= 0.5
        vals.append(
            (
                float(rgb),
                float(detail),
                float((a & b).sum() / (a | b).sum().clamp_min(1)),
                float((a & b).sum() / b.sum().clamp_min(1)),
            )
        )
    return dict(
        zip(("rgb", "detail", "silhouette", "coverage"), map(mean, zip(*vals)), strict=True),
        worst=min(v[3] for v in vals),
    )


def report(rows):
    for count in (1, 3):
        for mode in rows[0]["scores"]:
            s = [r["scores"][mode] for r in rows if r["count"] == count]
            print(
                count,
                mode,
                {k: round(mean(x[k] for x in s), 5) for k in s[0] if k not in ("thin", "hit", "near")},
                "thin",
                round(sum(x["hit"] for x in s) / sum(x["thin"] for x in s), 4),
                flush=True,
            )
    print([r for r in rows if r["name"] == "jet"][:1])


@torch.inference_mode()
def pilot():
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    heads = nn.ModuleList([Appearance(n) for n in (1, 9)]).cuda()
    saved = torch.load(DETAIL / "appearance-pilot.pt", map_location="cpu", weights_only=True)
    heads.load_state_dict(saved["state"])
    rows = []
    for group, name, target, images, cams in cases():
        _, base, code, result = encode(parent, mask, net, images, cams)
        refs = [render_rgba(target, c) for c in TEST]
        thin = thin_mask(target)
        scores = {}
        for mode, field, model in (
            ("stage19", base, None),
            ("current", result, None),
            ("constant", result, heads[0]),
            ("sh", result, heads[1]),
        ):
            pred = [render_rgba(field if model is None else model(code, field, c), c) for c in TEST]
            scores[mode] = {**geometry(field, target, thin), **metrics(pred, refs)}
        rows.append(dict(group=group, name=name, count=len(cams), scores=scores))
    write_html(RUN / "pilot.json", json.dumps(rows, allow_nan=False))
    report(rows)


if __name__ == "__main__":
    pilot()
