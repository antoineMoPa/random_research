"""Fit a bounded color correction to real source views while freezing opacity."""

import argparse
import json
import torch
from torch.nn import functional as F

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
from precision.pose_ensemble import predict
from precision.consensus import fuse


def fit(field, images, cams, steps=12):
    initial = field[..., :3]
    alpha = field[..., 3:]
    delta = torch.zeros_like(initial, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=0.045)
    for i in range(steps):
        optimizer.zero_grad(set_to_none=True)
        corrected = torch.cat(((initial + delta).clamp(0, 1), alpha), -1)
        loss = 0.015 * delta.square().sum()
        for view, cam in zip(images.unbind(1), cams, strict=True):
            pred = render_rgba(corrected, cam)
            error = (pred[..., :3] - view).movedim(-1, 1)
            high = error - F.avg_pool2d(error, 5, 1, 2)
            weight = pred[:, None, ..., 3].detach().square()
            loss = loss + ((error.square() + 0.6 * high.square()) * weight).sum()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(-0.3, 0.3)
    return torch.cat(((initial + delta.detach()).clamp(0, 1), alpha), -1)


def run(checkpoint):
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    model, step = loaded(RUN / f"{checkpoint}.pt")
    rows, panels = [], []
    for group, name, target, images, cams in cases():
        with torch.no_grad():
            fields = predict(parent, mask, net, images, cams, model)
            original = fuse(fields, len(cams), "anchor")
        optimized = fit(original, images, cams)
        assert torch.equal(optimized[..., 3], original[..., 3])
        modes = {
            "original": original,
            "quarter": original.lerp(optimized, 0.25),
            "half": original.lerp(optimized, 0.5),
            "full": optimized,
        }
        refs = [render_rgba(target, c) for c in TEST]
        thin = thin_mask(target)
        scores = {}
        views = [refs]
        for mode, field in modes.items():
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
        RUN / f"texture-{checkpoint}.json",
        json.dumps(dict(steps=step, rows=rows, summary=summary, panels=panels), allow_nan=False),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    run(p.parse_args().checkpoint)
