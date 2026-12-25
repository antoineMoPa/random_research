"""Learn neighboring-cell corrections with explicit supervision on flat patches."""

import argparse
import json
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

from precision.benchmark import RUN, thin_mask
from compact_geometry import SEED, TrainingRows, save, normalized_error, write_html
from precision.harmonics import encode
from compact_cell_detail import load_cell_model
from compact_local_detail import DETAIL, geometry_models, pattern_field, pipeline, render_rgba, image_detail
from precision.report import publish


def block(a, b, k=3):
    return nn.Sequential(nn.Conv3d(a, b, k, padding=k // 2), nn.GroupNorm(4, b), nn.SiLU())


class Surface(nn.Module):
    """Sparse-code features plus both frozen field estimates, decoded at three scales."""

    def __init__(self, extra=0):
        super().__init__()
        self.entry = block(24 + extra, 16, 1)
        self.halfres = nn.Sequential(block(16, 24), block(24, 24))
        self.context = nn.Sequential(block(24, 32), block(32, 32), block(32, 24))
        self.middle = block(48, 16)
        self.out = nn.Sequential(block(32, 16), nn.Conv3d(16, 4, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, code, base, field, extra=None):
        def up(x):
            return F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)

        def vertex(x):
            return F.avg_pool3d(F.pad(x, (1, 1) * 3), 2, 1)

        local = vertex(code)
        high = vertex(code - F.avg_pool3d(code, 3, 1, 1))
        inputs = [local, high, base.movedim(-1, 1), field.movedim(-1, 1)]
        if extra is not None:
            inputs.append(extra)
        x = self.entry(torch.cat(inputs, 1).contiguous(memory_format=torch.channels_last_3d))
        mid = self.halfres(F.avg_pool3d(x, 2))
        context = self.context(F.avg_pool3d(mid, 2))
        y = self.middle(torch.cat((mid, up(context)), 1))
        raw = self.out(torch.cat((x, up(y)), 1)).movedim(1, -1).float()
        # Parent logits provide an independent anchor where local opacity was lost.
        alpha = field[..., 3:]
        anchor = alpha.lerp(base[..., 3:], 0.5)
        shape = (torch.logit(anchor.clamp(1e-5, 1 - 1e-5)) + 6 * torch.tanh(raw[..., 3:] / 6)).sigmoid()
        color = (field[..., :3] + 0.5 * torch.tanh(raw[..., :3])).clamp(0, 1)
        return torch.cat((color, shape), -1)


def objective(pred, target, camera, thin_weight=1.0):
    occ = target[..., 3]
    alpha = pred[..., 3]
    flat = thin_mask(target)
    positive = normalized_error(-torch.log(alpha.clamp_min(1e-6)), occ * (1 + thin_weight * flat))
    negative = normalized_error(-torch.log((1 - alpha).clamp_min(1e-6)), 1 - occ)
    size = occ.sum().clamp_min(1)
    overlap = (alpha * occ).sum()
    dice = 1 - 2 * overlap / (alpha.sum() + size)
    bce = positive + negative * (1 - occ).sum() / size
    rgb = normalized_error((pred[..., :3] - target[..., :3]).abs().mean(-1), occ)
    p = render_rgba(pred, camera)
    t = render_rgba(target, camera)
    edge, color, _, detail = image_detail(p[..., :3], p[..., 3], t[..., :3], t[..., 3])
    silhouette = 1 - 2 * (p[..., 3] * t[..., 3]).sum() / (p[..., 3].sum() + t[..., 3].sum()).clamp_min(1)
    return 0.13 * bce + 0.8 * dice + 0.3 * rgb + 0.5 * edge + 0.7 * color + 2 * detail + 1.2 * silhouette


def train(name, steps, deadline):
    torch.manual_seed(SEED)
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    model = Surface().cuda().to(memory_format=torch.channels_last_3d)
    data = TrainingRows()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, fused=True)
    started = time.time()
    recipe = dict(
        name=name,
        steps=steps,
        seed=SEED,
        dataset=data.fields.digest,
        cell=pipeline.training.digest(DETAIL / "cells-image.pt"),
        parameters=sum(p.numel() for p in model.parameters()),
    )
    write_html(RUN / f"{name}-recipe.json", json.dumps(recipe, indent=2))
    avg = []
    last = 0
    for step in range(1, steps + 1):
        images, cams, target = data.batch(1, multiple=step % 2 == 0)
        if step % 4 == 0 or step % 4 == 1:
            # Alternate pattern assignment independently of input count.
            target = pattern_field(target, SEED + step, checker=step % 8 < 4)
            images = torch.stack(
                [pipeline.render_field(target, *c, side=64, alpha_aware=True) for c in cams], 1
            )
        _, base, code, field = encode(parent, mask, net, images, cams)
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = 0.00005 + 0.00045 * (1 + math.cos(math.pi * step / steps)) / 2
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(code, base, field)
        camera = ((137 * step) % 360, (23 * step) % 121 - 60)
        loss = objective(pred, target, camera)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        avg.append(float(loss))
        stop = time.time() >= deadline or step == steps
        if step in (1, 100) or step % 500 == 0 or stop:
            info = dict(
                step=step, elapsed=round(time.time() - started, 1), loss=sum(avg) / len(avg), complete=stop
            )
            print(info, flush=True)
            avg = []
            save(model, RUN / f"{name}.pt", recipe=recipe, **info)
            write_html(RUN / f"{name}-status.json", json.dumps(info))
            if step in (2000, 5000, 10000):
                save(model, RUN / f"{name}-{step}.pt", recipe=recipe, **info)
            if time.time() - last > 100 or stop:
                publish(
                    f"Flat-surface decoder · {step:,} steps. "
                    + ("Scoring on unseen views." if stop else "Training on local geometry and color.")
                )
                last = time.time()
        if stop:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=14000)
    p.add_argument("--deadline", type=int, required=True)
    p.add_argument("--name", default="surface")
    args = p.parse_args()
    train(args.name, args.steps, args.deadline)
