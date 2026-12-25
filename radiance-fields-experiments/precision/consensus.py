"""Compare uncertainty rejection and local color contrast after pose averaging."""

import argparse
import json

import torch
import torch.nn.functional as F

from precision.benchmark import (
    RUN,
    TEST,
    cases,
    thin_mask,
    render_rgba,
    geometry_models,
    load_cell_model,
    DETAIL,
    write_html,
    embed_rows,
)
from precision.evaluate import measure, loaded, summarize
from precision.pose_ensemble import predict, combine


def fuse(fields, count, mode):
    full = combine(fields)
    if mode == "single_pass":
        return fields[0]
    if mode == "mean":
        return full
    # A single photo provides less evidence for changing surface depth. Keep
    # its canonical geometry as an anchor. Multi-view fields have higher agreement.
    result = fields[0].lerp(full, 0.5) if count == 1 else full
    a = result[..., 3:]
    if count > 1:
        a = (a + 0.4 * a * (1 - a)).clamp(0, 1)
    rgb = result[..., :3]
    if mode in ("reject", "both", "strong"):
        # Downweight only low-mass disagreement. The 0.5 occupancy decision
        # is invariant. Thresholds are fixed across all scenes and angles.
        strength = 0.22 if mode != "strong" else 0.55
        a = a * a / (a + strength * (0.5 - a).relu()).clamp_min(1e-7)
    if mode in ("contrast", "both", "strong"):

        def smooth(x):
            return F.avg_pool3d(x.movedim(-1, 1), 5, 1, 2).movedim(1, -1)

        local = smooth(rgb * a) / smooth(a).clamp_min(1e-5)
        rgb = (rgb + 0.5 * (rgb - local)).clamp(0, 1)
    return torch.cat((rgb, a), -1)


@torch.inference_mode()
def run(checkpoint):
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    model, steps = loaded(RUN / f"{checkpoint}.pt")
    rows, panels = [], []
    modes = ("single_pass", "anchor", "reject", "contrast", "both", "strong")
    for group, name, target, images, cams in cases():
        fields = predict(parent, mask, net, images, cams, model)
        refs = [render_rgba(target, c) for c in TEST]
        thin = thin_mask(target)
        scores = {}
        views = [refs]
        for mode in modes:
            field = fuse(fields, len(cams), mode)
            scores[mode], pred = measure(field, target, refs, thin)
            views.append(pred)
        if name in ("jet", "cathedral", "Seven-step colored staircase", "Open colored lattice"):
            panels.append(
                dict(
                    name=name,
                    count=len(cams),
                    group=group,
                    rows=["target", *modes],
                    image=embed_rows([[v[k][0, ..., :3] for k in (0, 1, 4, 6)] for v in views]),
                )
            )
        rows.append(dict(group=group, name=name, count=len(cams), scores=scores))
        if len(rows) % 24 == 0:
            print(len(rows), flush=True)
    summary = summarize(rows)
    write_html(
        RUN / f"consensus-{checkpoint}.json",
        json.dumps(dict(steps=steps, rows=rows, summary=summary, panels=panels), allow_nan=False),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    run(p.parse_args().checkpoint)
