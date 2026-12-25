"""Train a native-resolution image branch and a tiled 64³ or 128³ 3D decoder."""

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from compact_geometry import depth_target, pose, write_html
from precision.harmonics import encode
from precision.report import publish
from precision.scale_data import TRAIN, CAMERAS
from precision.viewer import Model, RUN

SEED = 20261225


@lru_cache(maxsize=32)
def sample(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: torch.from_numpy(data[k]) for k in data.files}


def batch(folder, name, side, count, device):
    data = sample(folder / f"{name}.npz")
    field = torch.zeros(side**3, 4, device=device)
    field[data[f"i{side}"].to(device).long()] = data[f"v{side}"].to(device).float()
    rgb = data["views"][:count, ..., :3].to(device).float()
    return rgb, field.reshape(1, side, side, side, 4)


def resize_field(field, n):
    if field.shape[1] == n:
        return field
    # Interpolate mass, then preserve the original optical thickness over a unit ray.
    a = field[..., 3:]
    mass = torch.cat((field[..., :3] * a, a), -1).movedim(-1, 1)
    mass = F.interpolate(mass, size=(n, n, n), mode="trilinear", align_corners=True).movedim(1, -1)
    alpha = mass[..., 3:].clamp(0, 1)
    color = mass[..., :3] / alpha.clamp_min(1e-6)
    return torch.cat((color, 1 - (1 - alpha).pow((field.shape[1] - 1) / (n - 1))), -1)


@torch.no_grad()
def frozen(model, rgb, cams):
    small = F.avg_pool2d(rgb.movedim(-1, 1), 4).movedim(1, -1)[None]
    _, base, code, current = encode(model.parent, model.mask, model.net, small, cams)
    field = model.decoder(small, cams, code, base, current)
    depths = torch.stack([depth_target(field, c)[0] for c in cams]).movedim(-1, 1)
    return field, depths


class Detail(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(6, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 8, 3, padding=1)
        )
        self.volume = nn.Sequential(
            nn.Conv3d(20, 16, 1),
            nn.SiLU(),
            nn.Conv3d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv3d(16, 4, 1),
        )
        nn.init.zeros_(self.volume[-1].weight)
        nn.init.zeros_(self.volume[-1].bias)

    def planes(self, rgb, res):
        x = rgb.movedim(-1, 1)
        if res == 64:
            x = F.avg_pool2d(x, 4)
        high = x - F.avg_pool2d(x, 5, 1, 2)
        return self.image(torch.cat((x, high), 1))

    def slab(self, field, planes, depths, cams, lo, hi):
        # Include one vertex of overlap for the only 3x3x3 convolution.
        n = field.shape[1]
        left, right = max(lo - 1, 0), min(n, hi + 1)
        t = torch.linspace(-1, 1, n, device=field.device)
        xyz = torch.stack(torch.meshgrid(t[left:right], t, t, indexing="ij"), -1).reshape(-1, 3)
        sy, cy, sp, cp = pose(cams, field.device)[:, :4].unbind(1)
        u = torch.stack((cy, torch.zeros_like(cy), -sy), 1)
        v = torch.stack((-sy * sp, cp, -cy * sp), 1)
        f = torch.stack((-sy * cp, -sp, -cy * cp), 1)
        grid = torch.stack((u @ xyz.T, v @ xyz.T), -1).unsqueeze(2) / 1.08
        feats = F.grid_sample(planes, grid, align_corners=False).squeeze(-1)
        maps = F.grid_sample(depths, grid, align_corners=False).squeeze(-1)
        delta = (f @ xyz.T) / (2 * math.sqrt(3)) + 0.5 - maps[:, 0]
        weights = (maps[:, 1] * torch.exp(-delta.square() / 0.0012))[:, None]
        close = (weights * feats).sum(0) / weights.sum(0).clamp_min(0.1)
        fused = torch.cat((close, feats.mean(0)), 0).reshape(1, 16, right - left, n, n)
        base = field[:, left:right]
        x = torch.cat((base.movedim(-1, 1), fused), 1)
        raw = self.volume(x.contiguous(memory_format=torch.channels_last_3d)).movedim(1, -1)
        raw = raw[:, lo - left : hi - left]
        base = field[:, lo:hi]
        rgb = (base[..., :3] + 0.5 * raw[..., :3].tanh()).clamp(0, 1)
        alpha = (
            torch.logit(base[..., 3:].clamp(1e-5, 1 - 1e-5)) + 6 * torch.tanh(raw[..., 3:] / 6)
        ).sigmoid()
        return torch.cat((rgb, alpha), -1)

    def forward(self, field, planes, depths, cams, tile=16):
        n = field.shape[1]
        return torch.cat(
            [self.slab(field, planes, depths, cams, i, min(i + tile, n)) for i in range(0, n, tile)], 1
        )


def update(head, opt, rgb, target, field, depths, cams, res, tile, occupancy=False):
    opt.zero_grad(set_to_none=True)
    planes = head.planes(rgb, res)
    # Accumulate feature gradients slab by slab and backpropagate once through the 2D network.
    leaf = planes.detach().requires_grad_()
    n = target.shape[1]
    mass = target[..., 3].sum().clamp_min(1)
    total = mass.new_zeros(())
    for lo in range(0, n, tile):
        hi = min(n, lo + tile)
        pred = head.slab(field, leaf, depths, cams, lo, hi)
        truth = target[:, lo:hi]
        a = truth[..., 3]
        shape = F.binary_cross_entropy(pred[..., 3], a, reduction="sum")
        color = ((pred[..., :3] - truth[..., :3]).abs().mean(-1) * a).sum()
        loss = (shape + 3 * color) / mass
        if occupancy:
            # Soft threshold recall plus an explicit false-positive cost. The global
            # normalizer makes this loss additive across slabs, including empty ones.
            soft = torch.sigmoid((pred[..., 3] - 0.5) * 16)
            hit = (a >= 0.5).float()
            miss = ((1 - soft) * hit).sum()
            false = (soft * (1 - hit)).sum()
            loss = loss + (4 * miss + 1.5 * false) / mass
        loss.backward()
        total += loss.detach()
    planes.backward(leaf.grad)
    nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return total


def train(model, args, side, res):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    head = Detail().cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=0.002)
    tag = f"scale-{res}-{side}"
    publish(
        f"{args.name} · Training a {res}px local encoder and {side}³ field on 19 native meshes · {args.steps} updates."
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    times = []
    names = []
    for step in range(args.steps):
        if not names:
            names = list(rng.permutation(TRAIN))
        count = 1 if step % 2 == 0 else 3
        cams = CAMERAS[:count]
        start = time.monotonic()
        rgb, target = batch(args.folder, names.pop(), side, count, "cuda")
        field, depths = frozen(model, rgb, cams)
        field = resize_field(field, side)
        loss = update(head, opt, rgb, target, field, depths, cams, res, args.tile, args.occupancy)
        torch.cuda.synchronize()
        times.append(time.monotonic() - start)
        if step == 3 or (step + 1) % 50 == 0 or step + 1 == args.steps:
            print(
                tag,
                step + 1,
                float(loss),
                statistics.mean(times[-20:]),
                torch.cuda.max_memory_reserved() / 1e9,
                flush=True,
            )
    warm = times[4:]
    info = dict(
        occupancy=args.occupancy,
        side=side,
        res=res,
        seed=SEED,
        steps=args.steps,
        tile=args.tile,
        seconds=sum(times),
        step_s=statistics.mean(warm),
        one_s=statistics.mean(warm[::2]),
        three_s=statistics.mean(warm[1::2]),
        peak_gb=torch.cuda.max_memory_reserved() / 1e9,
        allocated_gb=torch.cuda.max_memory_allocated() / 1e9,
        parameters=sum(p.numel() for p in head.parameters()),
        gpu=torch.cuda.get_device_name(),
    )
    out = RUN / f"{args.name}-{tag}"
    torch.save(dict(info=info, state=head.state_dict()), out.with_suffix(".pt"))
    write_html(out.with_suffix(".json"), json.dumps(info, indent=2))
    print(info, flush=True)
    publish(
        f"{res}px → {side}³ pilot · {args.steps} steps at {info['step_s']:.3f} s/step. Quality evaluation pending."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--tile", type=int, default=16)
    p.add_argument("--name", default="pilot")
    p.add_argument("--occupancy", action="store_true")
    p.add_argument("--variant", choices=["256-64", "256-128", "64-128", "64-64"])
    args = p.parse_args()
    if args.steps < 6 or args.tile < 1:
        p.error("Use at least six steps and a positive tile width")
    torch.cuda.set_per_process_memory_fraction(0.55)
    model = Model("cuda")
    for side, res in [(64, 256), (128, 256), (128, 64), (64, 64)]:
        if not args.variant or args.variant == f"{res}-{side}":
            train(model, args, side, res)
