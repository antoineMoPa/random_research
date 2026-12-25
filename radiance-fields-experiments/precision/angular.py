"""Paired source-direction trial with a consistent, view-independent 3D output."""

import argparse
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from compact_cell_detail import load_cell_model
from precision.benchmark import RUN, thin_mask
from compact_geometry import SEED, TrainingRows, normalized_error, save, write_html
from precision.harmonics import encode
from compact_local_detail import DETAIL, geometry_models, pattern_field, pipeline, render_rgba
from precision.report import publish
from precision.projected import ProjectedSurface, losses


def warm_start(checkpoint, angular):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["recipe"]["cell"] == pipeline.training.digest(DETAIL / "cells-image.pt")
    model = ProjectedSurface(angular=angular, control=not angular)
    key = "surface.entry.0.weight"
    enlarged = torch.zeros_like(model.state_dict()[key])
    enlarged[:, : saved["state"][key].shape[1]] = saved["state"][key]
    saved["state"][key] = enlarged
    model.load_state_dict(saved["state"])
    return model


def detail_loss(pred, target, camera):
    view = render_rgba(pred, camera)
    ref = render_rgba(target, camera)

    def highpass(x):
        rgb = x[..., :3].movedim(-1, 1)
        return rgb - F.avg_pool2d(rgb, 5, 1, 2)

    mask = -F.max_pool2d(-ref[..., 3][:, None], 3, 1, 1)
    a, b = highpass(view) * mask, highpass(ref) * mask
    # Match signed detail at the target location, not just the frequency energy.
    denominator = a.square().sum() + b.square().sum()
    structure = 1 - 2 * (a * b).sum() / denominator.clamp_min(0.05)
    alpha = view[..., 3]
    reference = ref[..., 3]
    coverage = normalized_error((reference - alpha).relu(), reference)
    false = normalized_error((alpha - reference).relu(), alpha.detach())
    color = normalized_error((view[..., :3] - ref[..., :3]).abs().mean(-1), reference)
    return 0.35 * structure + 0.7 * coverage + 0.45 * false + 0.7 * color


def batch(data, step, seed):
    images, cams, target = data.batch(1, multiple=step % 2 == 0)
    # Allocate separate subsets to varied camera poses, squeezed geometry and
    # procedural textures. No evaluation templates or held-out inputs are used.
    if step % 13 in (0, 1):
        axis = (step // 13) % 3
        size = [64] * 3
        size[axis] = 2 + (step // 39) % 4
        packed = F.adaptive_max_pool3d(target[..., 3][:, None], size)
        color = F.adaptive_avg_pool3d((target[..., :3] * target[..., 3:]).movedim(-1, 1), size)
        opacity = F.adaptive_avg_pool3d(target[..., 3][:, None], size)
        slab = torch.cat((color / opacity.clamp_min(1e-6), packed), 1).movedim(1, -1)
        target = torch.zeros_like(target)
        target.narrow(axis + 1, (64 - size[axis]) // 2, size[axis]).copy_(slab)
    elif step % 7 in (2, 3):
        target = pattern_field(target, seed + step, checker=step % 4 < 2)
    elif step % 5 != 0:
        return images, cams, target
    if step % 3 == 1:
        cams = [(int(data.rng.integers(360)), int(data.rng.integers(-50, 51))) for _ in cams]
    images = torch.stack([pipeline.render_field(target, *c, side=64, alpha_aware=True) for c in cams], 1)
    return images, cams, target


def train(name, initial, steps, deadline, seed, angular):
    torch.manual_seed(seed)
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    model = warm_start(initial, angular).cuda()
    model.surface.to(memory_format=torch.channels_last_3d)
    data = TrainingRows()
    data.rng = np.random.default_rng(seed)
    data.noise.manual_seed(seed + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0002, fused=True)
    recipe = dict(
        name=name,
        steps=steps,
        seed=seed,
        dataset=data.fields.digest,
        cell=pipeline.training.digest(DETAIL / "cells-image.pt"),
        parameters=sum(p.numel() for p in model.parameters()),
        features=8,
        angular=angular,
        control=not angular,
        initial=initial.name,
        initial_sha256=pipeline.training.digest(initial),
    )
    write_html(RUN / f"{name}-recipe.json", json.dumps(recipe, indent=2))
    started = time.time()
    avg = []
    last = 0
    for step in range(1, steps + 1):
        images, cams, target = batch(data, step, seed)
        _, base, code, current = encode(parent, mask, net, images, cams)
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = 0.000025 + 0.000175 * (1 + math.cos(math.pi * step / steps)) / 2
        pred = model(images, cams, code, base, current, amp=True)
        camera = ((137 * step + 29) % 360, (23 * step) % 121 - 60)
        secondary = ((97 * step + 148) % 360, (31 * step) % 125 - 62)
        objective = losses(pred, target, base, current, camera) + detail_loss(pred, target, secondary)
        # Preserve plausible high-confidence surfaces, with a stronger signal
        # where a flat patch was visible in the original parent.
        flat = thin_mask(target)
        support = flat & (base[..., 3] > 0.5)
        objective = objective + 0.09 * normalized_error((0.65 - pred[..., 3]).relu(), support.float())
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        avg.append(float(objective))
        stop = time.time() >= deadline or step == steps
        if step in (1, 100) or step % 500 == 0 or stop:
            info = dict(
                step=step, elapsed=round(time.time() - started, 1), loss=sum(avg) / len(avg), complete=stop
            )
            print(name, info, flush=True)
            avg = []
            save(model, RUN / f"{name}.pt", recipe=recipe, **info)
            write_html(RUN / f"{name}-status.json", json.dumps(info))
            if step in (2000, 6000):
                save(model, RUN / f"{name}-{step}.pt", recipe=recipe, **info)
            if time.time() - last > 100 or stop:
                trial = (
                    "Spherical harmonics on input features"
                    if angular
                    else "Matched control without directional features"
                )
                action = "Evaluation pending." if stop else "Testing flat surfaces and texture."
                publish(f"{trial} · step {step:,} of {steps:,}. {action}")
                last = time.time()
        if stop:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--deadline", type=int, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--initial", default="projected.pt")
    p.add_argument("--angular", action="store_true")
    p.add_argument("--seed", type=int, default=SEED + 14000)
    args = p.parse_args()
    train(args.name, RUN / args.initial, args.steps, args.deadline, args.seed, args.angular)
