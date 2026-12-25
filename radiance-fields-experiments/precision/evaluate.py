"""Evaluate paired geometry and novel texture metrics without per-scene tuning."""

import argparse
import json
from statistics import mean

import torch
from torch.nn import functional as F

from precision.benchmark import (
    RUN,
    TEST,
    cases,
    geometry,
    metrics,
    thin_mask,
    pipeline,
    render_rgba,
    encode,
    geometry_models,
    load_cell_model,
    DETAIL,
    write_html,
    embed_rows,
)
from compact_local_detail import local_errors
from precision.surface import Surface


def texture_energy(pred, refs):
    def high(x):
        c = x[..., :3].movedim(-1, 1)
        return c - F.avg_pool2d(c, 5, 1, 2)

    ref = torch.cat(refs, 0)
    mask = -F.max_pool2d(-ref[..., 3][:, None], 3, 1, 1)
    x, y = high(torch.cat(pred, 0)) * mask, high(ref) * mask
    scale = (y * y).sum().clamp_min(1e-6)
    # Correlation rewards texture at the right location. Energy alone rewards noise.
    return dict(
        energy=float(((x * x).sum() / scale).sqrt()),
        corr=float((x * y).sum() / ((x * x).sum() * scale).sqrt().clamp_min(1e-6)),
    )


def measure(field, target, refs, thin):
    pred = [render_rgba(field, c) for c in TEST]
    boundary, _, voxel_color = local_errors(field, target)
    return (
        dict(
            **geometry(field, target, thin),
            **metrics(pred, refs),
            **texture_energy(pred, refs),
            boundary=float(boundary),
            voxel_color=float(voxel_color),
        ),
        pred,
    )


def loaded(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["recipe"]["cell"] == pipeline.training.digest(DETAIL / "cells-image.pt")
    if "features" in saved["recipe"]:
        from precision.projected import ProjectedSurface

        model = ProjectedSurface(
            angular=saved["recipe"].get("angular", False), control=saved["recipe"].get("control", False)
        )
    else:
        model = Surface()
    model.load_state_dict(saved["state"])
    return model.cuda().eval(), saved["step"]


def summarize(rows):
    summary = {}
    for count in sorted({r["count"] for r in rows}):
        summary[count] = {}
        for mode in rows[0]["scores"]:
            s = [r["scores"][mode] for r in rows if r["count"] == count]
            out = {k: mean(x[k] for x in s) for k in s[0] if k not in ("thin", "near", "hit")}
            out["flat"] = sum(x["hit"] for x in s) / max(1, sum(x["thin"] for x in s))
            out["near"] = sum(x["near"] for x in s) / max(1, sum(x["thin"] for x in s))
            summary[count][mode] = out
            print(count, mode, " ".join(f"{k}={v:.4f}" for k, v in out.items()), flush=True)
    return summary


@torch.inference_mode()
def evaluate(names, tag):
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    candidates = {name: loaded(RUN / f"{name}.pt") for name in names}
    rows, panels = [], []
    for group, name, target, images, cams in cases():
        latent, base, code, current = encode(parent, mask, net, images, cams)
        refs = [render_rgba(target, c) for c in TEST]
        thin = thin_mask(target)
        fields = {"stage19": base, "current": current}
        for label, (model, _) in candidates.items():
            if isinstance(model, Surface):
                fields[label] = model(code, base, current)
            else:
                fields[label] = model(images, cams, code, base, current)
        scores = {}
        gallery = [refs]
        for mode, field in fields.items():
            scores[mode], pred = measure(field, target, refs, thin)
            gallery.append(pred)
        if name in ("jet", "cathedral", "Seven-step colored staircase", "Open colored lattice"):
            angles = (0, 1, 4, 6)
            panels.append(
                dict(
                    group=group,
                    name=name,
                    count=len(cams),
                    rows=["target", *fields],
                    angles=[TEST[k] for k in angles],
                    image=embed_rows([[r[k][0, ..., :3] for k in angles] for r in gallery]),
                )
            )
        rows.append(dict(group=group, name=name, count=len(cams), scores=scores))
    assert len(rows) == 96
    summary = summarize(rows)
    write_html(
        RUN / f"{tag}.json",
        json.dumps(
            dict(
                rows=rows,
                summary=summary,
                steps={k: v[1] for k, v in candidates.items()},
                angles=TEST,
                panels=panels,
            ),
            allow_nan=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    evaluate(args.names, args.tag)
