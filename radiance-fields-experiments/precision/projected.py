"""Encode a small feature plane per input pose, then lift it into the local decoder."""

import argparse
import json
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

from compact_cell_detail import load_cell_model
from precision.benchmark import RUN, thin_mask
from compact_geometry import SEED, TrainingRows, depth_target, normalized_error, pose, save, write_html
from precision.harmonics import encode
from compact_local_detail import DETAIL, geometry_models, image_detail, pattern_field, pipeline, render_rgba
from precision.report import publish
from precision.surface import Surface


class ProjectedSurface(nn.Module):
    def __init__(self, angular=False, control=False):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(12, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 8, 1),
        )
        self.angular = angular
        self.control = control
        self.surface = Surface(extra=32 if angular or control else 16)

    def planes(self, images, cams, current):
        # Preserve source texture before spatial pooling. Render differences give
        # the encoder a cue for missing foreground and incorrect colors.
        seen = torch.stack([render_rgba(current, c) for c in cams], 1)
        rgb = images.flatten(0, 1).movedim(-1, 1)
        pred = seen.flatten(0, 1).movedim(-1, 1)
        residual = rgb - pred[:, :3]
        high = rgb - F.avg_pool2d(rgb, 5, 1, 2)
        contrast = (
            (rgb - rgb.new_tensor(pipeline.BACKGROUND)[None, :, None, None]).abs().amax(1, keepdim=True)
        )
        x = torch.cat((rgb, residual, high, pred[:, 3:], contrast, contrast.clamp(max=0.12) * 8), 1)
        compressed = self.encoder(x).float().unflatten(0, images.shape[:2])
        return compressed + (compressed.half().float() - compressed).detach()

    def project(self, planes, cams, field):
        # Poses and the reconstructed field suffice at replay time.
        side = field.shape[1]
        batch, count = planes.shape[:2]
        axis = torch.linspace(-1, 1, side, device=field.device)
        xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
        sy, cy, sp, cp = pose(cams, field.device)[:, :4].unbind(1)
        right = torch.stack((cy, torch.zeros_like(sy), -sy), -1)
        up = torch.stack((-sy * sp, cp, -cy * sp), -1)
        forward = torch.stack((-sy * cp, -sp, -cy * cp), -1)
        uv = torch.stack((xyz @ right.T, xyz @ up.T), -1).transpose(0, 1) / 1.08
        grid = uv[:, :, None].repeat(batch, 1, 1, 1)
        depth = torch.stack([depth_target(field, c, side=64) for c in cams], 1).movedim(-1, 2)
        sampled = F.grid_sample(torch.cat((planes, depth), 2).flatten(0, 1), grid, align_corners=False)
        sampled = sampled.reshape(batch, count, 10, side, side, side)
        z = (xyz @ forward.T).T.reshape(1, count, 1, side, side, side) / (2 * math.sqrt(3)) + 0.5
        delta = z - sampled[:, :, 8:9]
        opacity = sampled[:, :, 9:]
        weights = opacity * torch.exp(-delta.square() / 0.0012)
        features = sampled[:, :, :8]
        close = (weights * features).sum(1) / weights.sum(1).clamp_min(0.1)
        # Pooled unoccluded and all-ray features stay separate so absent base
        # geometry can receive evidence from every input silhouette.
        result = torch.cat((close, features[:, :, :4].mean(1), features[:, :, :4].amin(1)), 1)
        if self.control:
            return torch.cat((result, torch.zeros_like(result)), 1)
        if not self.angular:
            return result
        # Encode which directions see a feature, then decode one consistent RGBA
        # grid. The two per-view signals share the same archived FP16 planes.
        from precision.harmonics import basis

        harmonics = planes.new_tensor([basis(c)[1:] for c in cams])
        signals = features[:, :, 4:6].reshape(batch, count, -1)
        moments = torch.matmul(harmonics.T, signals).reshape(batch, 16, side, side, side) / count
        return torch.cat((result, moments), 1)

    def decode(self, planes, cams, code, base, current, amp=False):
        projected = self.project(planes, cams, current)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            return self.surface(code, base, current, projected)

    def forward(self, images, cams, code, base, current, amp=False):
        return self.decode(self.planes(images, cams, current), cams, code, base, current, amp)


def load_projected(path, cell_sha256, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = saved["recipe"]
    if config["cell"] != cell_sha256 or config.get("features") != 8:
        raise ValueError("Use the projected decoder trained with this cell checkpoint")
    model = ProjectedSurface(angular=config.get("angular", False), control=config.get("control", False))
    model.load_state_dict(saved["state"])
    return model.to(device).eval().requires_grad_(False)


def losses(result, truth, base, current, camera):
    p = result[..., 3]
    t = truth[..., 3]
    flat = thin_mask(truth)
    mass = t.sum().clamp_min(1)
    anchor = (base[..., 3] + current[..., 3]) * 0.5
    # A render can look opaque with many samples below the occupancy cutoff.
    # Penalize those missed cells while separately penalizing false positives.
    hard = torch.sigmoid((p - 0.5) * 16)
    target = (t >= 0.5).float()
    hit = (hard * target).sum()
    coverage = (1 - hit / target.sum().clamp_min(1)) + 0.45 * normalized_error(1 - hard, flat.float())
    overlap = 1 - 2 * hit / (hard.sum() + target.sum()).clamp_min(1)
    retain = (anchor - p).relu().mul((anchor > 0.5).float()).sum() / mass
    boundary = (p - t).abs().sum() / mass
    occupied_color = normalized_error((result[..., :3] - truth[..., :3]).abs().mean(-1), t)
    pred = render_rgba(result, camera)
    ref = render_rgba(truth, camera)
    edge, rgb, local, detail = image_detail(pred[..., :3], pred[..., 3], ref[..., :3], ref[..., 3])
    silhouette = 1 - 2 * (pred[..., 3] * ref[..., 3]).sum() / (
        pred[..., 3].sum() + ref[..., 3].sum()
    ).clamp_min(1)
    return (
        1.2 * overlap
        + 0.28 * coverage
        + 0.17 * boundary
        + 0.25 * retain
        + 0.4 * occupied_color
        + 0.5 * edge
        + 1.3 * silhouette
        + 0.7 * rgb
        + 0.5 * local
        + 2 * detail
    )


def train(name, steps, deadline, seed):
    torch.manual_seed(seed)
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    model = ProjectedSurface().cuda()
    model.surface.to(memory_format=torch.channels_last_3d)
    data = TrainingRows()
    if seed != SEED:
        import numpy as np

        data.rng = np.random.default_rng(seed)
        data.noise.manual_seed(seed + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00045, fused=True)
    recipe = dict(
        name=name,
        steps=steps,
        seed=seed,
        dataset=data.fields.digest,
        cell=pipeline.training.digest(DETAIL / "cells-image.pt"),
        parameters=sum(p.numel() for p in model.parameters()),
        features=8,
    )
    write_html(RUN / f"{name}-recipe.json", json.dumps(recipe, indent=2))
    avg = []
    started = time.time()
    last = 0
    for step in range(1, steps + 1):
        images, cams, target = data.batch(1, multiple=step % 2 == 0)
        if step % 5 in (0, 1):
            target = pattern_field(target, seed + step, checker=step % 4 < 2)
            images = torch.stack(
                [pipeline.render_field(target, *c, side=64, alpha_aware=True) for c in cams], 1
            )
        _, base, code, field = encode(parent, mask, net, images, cams)
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = 0.00004 + 0.00041 * (1 + math.cos(math.pi * step / steps)) / 2
        pred = model(images, cams, code, base, field, amp=True)
        camera = ((137 * step) % 360, (23 * step) % 121 - 60)
        loss = losses(pred, target, base, field, camera)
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
            if step in (2000, 5000, 10000, 15000):
                save(model, RUN / f"{name}-{step}.pt", recipe=recipe, **info)
            if time.time() - last > 100 or stop:
                action = (
                    "Evaluating unseen angles." if stop else "Training to recover texture and thin surfaces."
                )
                publish(f"Projected image features · step {step:,} of {steps:,}. {action}")
                last = time.time()
        if stop:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=18000)
    p.add_argument("--deadline", type=int, required=True)
    p.add_argument("--name", default="projected")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    train(args.name, args.steps, args.deadline, args.seed)
