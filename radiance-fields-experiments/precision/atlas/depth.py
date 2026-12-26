"""Predict first and last occupied depth for each input pixel and estimate uncertainty."""

import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from . import SEED, WORK
from .scenes import BG, RIG, basis, draw, load, hashes, HOLDOUT
from .report import publish


def block(c, d, s=1):
    return nn.Sequential(
        nn.Conv2d(c, d, 3, s, 1, bias=False),
        nn.GroupNorm(8, d),
        nn.SiLU(),
        nn.Conv2d(d, d, 3, 1, 1, bias=False),
        nn.GroupNorm(8, d),
        nn.SiLU(),
    )


class Depth(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(8, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 16, 3, padding=1), nn.SiLU()
        )
        self.down = nn.ModuleList(
            [block(16, 32, 2), block(32, 48, 2), block(48, 64, 2), block(64, 96, 2), block(96, 128, 2)]
        )
        self.core = nn.Sequential(block(128, 160, 2), block(160, 160))
        self.up = nn.ModuleList(
            [block(288, 128), block(224, 96), block(160, 64), block(112, 48), block(80, 32)]
        )
        self.out = nn.Conv2d(32, 4, 1)
        t = (torch.arange(256) + 0.5) / 128 - 1
        y, x = torch.meshgrid(t, t, indexing="ij")
        self.register_buffer("pos", torch.stack([x, y])[None], persistent=False)

    def forward(self, rgb, cams):
        x = rgb.movedim(-1, 1)
        bg = x.new_tensor(BG)[None, :, None, None]
        mask = ((x - bg).abs().amax(1, keepdim=True) * 40).clamp_max(1)
        pitch = torch.deg2rad(cams[:, 1])
        attitude = torch.stack([pitch.sin(), pitch.cos()], -1)[:, :, None, None]
        image = torch.cat(
            [(x - bg) * 3, mask, self.pos.expand(len(x), -1, -1, -1), attitude.expand(-1, -1, 256, 256)], 1
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=rgb.is_cuda):
            h = self.stem(image)
            links = []
            for layer in self.down:
                h = layer(h)
                links.append(h)
            h = self.core(h)
            for layer, skip in zip(self.up, reversed(links)):
                h = layer(torch.cat([skip, F.interpolate(h, scale_factor=2, mode="nearest")], 1))
            raw = self.out(h).float()
        center, thickness, noise1, noise2 = raw.unbind(1)
        mid = center.tanh()
        half = 0.95 * (thickness - 1.3).sigmoid()
        depth = torch.stack([mid - half, mid + half], 1)
        dev = 0.01 + 0.35 * torch.stack([noise1, noise2], 1).sigmoid()
        return depth, dev


def training_batch(keys, rng):
    pts = [load(key) for key in keys]
    n = len(keys)
    points = torch.as_tensor(np.concatenate(pts), device="cuda")
    owner = torch.as_tensor(np.repeat(np.arange(n), [len(p) for p in pts]), device="cuda")
    cams = rng.uniform([0, -35], [360, 60], size=(n, 2, 2))
    cams[: n // 2, 0] = RIG[0]
    cams[n // 2 :, 0] = np.array(RIG)[rng.integers(0, 3, n - n // 2)]
    cams = torch.tensor(cams, device="cuda", dtype=torch.float32)
    rgb, truth = draw(points, cams, 256, owner, layers=True)
    rgb = rgb.flatten(0, 1)
    if rng.random() < 0.5:
        bg = rgb.new_tensor(BG)
        rgb = ((rgb - bg) * (0.75 + 0.5 * torch.rand((2 * n, 1, 1, 3), device="cuda")) + bg).clamp(0, 1)
    if rng.random() < 0.4:
        rgb = F.avg_pool2d(rgb.movedim(-1, 1), 3, 1, 1, count_include_pad=False).movedim(1, -1)
    pose = cams.flatten(0, 1)
    pose[:, 1] += torch.randn_like(pose[:, 1]) * rng.choice([0.0, 1.0, 4.0])
    truth = truth.flatten(0, 1).movedim(-1, 1)
    mask = F.avg_pool2d(truth[:, 2:], 2)
    depth = F.avg_pool2d(truth[:, :2] * truth[:, 2:], 2) / mask.clamp_min(0.001)
    return rgb, pose, depth, mask


def objectives(depth, dev, target, mask):
    mass = mask.sum().clamp_min(1)
    diff = depth - target
    err = (diff.abs() * mask).sum() / mass
    calibration = ((diff.detach().abs() / dev + dev.log()) * mask).sum() / mass
    edge = 0
    for axis in (2, 3):
        overlap = mask.narrow(axis, 0, 127) * mask.narrow(axis, 1, 127)
        edge = edge + (diff.diff(dim=axis).abs() * overlap).sum() / mass
    return err + 0.7 * edge + 0.014 * calibration, err / 2, edge / 4


def train(epochs=6, bs=6):
    torch.cuda.set_per_process_memory_fraction(0.49)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED + 32)
    net = Depth().to("cuda", memory_format=torch.channels_last)
    keys = hashes()[HOLDOUT:]
    total = epochs * len(keys) // bs
    opt = torch.optim.AdamW(net.parameters(), lr=0.0006)
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0006, total_steps=total, pct_start=0.055)
    t0 = time.monotonic()
    step = 0
    accumulated = []
    print("Parameters", sum(p.numel() for p in net.parameters()), flush=True)
    for epoch in range(epochs):
        rng.shuffle(keys)
        for i in range(0, len(keys), bs):
            rgb, cams, target, mask = training_batch(keys[i : i + bs], rng)
            opt.zero_grad(set_to_none=True)
            predictions = net(rgb, cams)
            values = objectives(*predictions, target, mask)
            values[0].backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            lr.step()
            step += 1
            accumulated.append(torch.stack(values).detach())
            if step in (1, 5) or step % 100 == 0:
                print(
                    step,
                    torch.stack(accumulated).mean(0).tolist(),
                    round((time.monotonic() - t0) / step, 3),
                    round(torch.cuda.max_memory_reserved() / 1e9, 3),
                    flush=True,
                )
                accumulated = []
            if step % 500 == 0 or step == 10:
                torch.save(dict(step=step, state=net.state_dict()), WORK / "depth.tmp")
                (WORK / "depth.tmp").replace(WORK / "depth.pt")
                publish(
                    f"Learning front and back surface depth · {step:,} of {total:,} updates. Testing whether predicting thickness helps unfamiliar flat objects."
                )


def load_depth(device="cuda"):
    state = torch.load(WORK / "depth.pt", weights_only=True, map_location="cpu")
    net = Depth()
    net.load_state_dict(state["state"])
    return net.to(device).eval().requires_grad_(False)


if __name__ == "__main__":
    train()


def planes(net, rgb, cams):
    angles = rgb.new_tensor(cams)
    x = rgb.movedim(-1, 1)
    mask = ((x - x.new_tensor(BG)[None, :, None, None]).abs().amax(1, keepdim=True) * 40).clamp_max(1)
    depth, dev = net(rgb, angles)
    base = F.interpolate(torch.cat([depth, dev], 1), size=(256, 256), mode="bilinear", align_corners=False)
    edge = mask * F.max_pool2d(1 - mask, 5, 1, 2)
    return torch.cat([x, mask, base, edge], 1)


def shell(net, rgb, cams, side=128):
    """Direct surface hypothesis. Endpoint Gaussians with a side wall on silhouette edges."""
    maps = planes(net, rgb, cams)
    rot = basis(rgb.new_tensor(cams))
    t = torch.linspace(-1, 1, side, device=rgb.device)
    fields = []
    for slab in t.split(12):
        xyz = torch.stack(torch.meshgrid(slab, t, t, indexing="ij"), 0).reshape(3, -1)
        projected = rot @ xyz
        uv = (projected[:, :2] / 1.08).transpose(1, 2).unsqueeze(2)
        pixel = F.grid_sample(maps, uv, align_corners=False).squeeze(-1)
        z = projected[:, 2:3]
        a = pixel[:, 3:4]
        l = z - pixel[:, 4:5]
        h = pixel[:, 5:6] - z
        margin = torch.minimum(l, h)
        peak = torch.exp(-0.5 * (margin / 0.014).square())
        wall = pixel[:, 8:9] * (margin > 0) * 0.85
        est = torch.maximum(peak, wall) * a
        if len(cams) > 1:
            agreement = (torch.sigmoid((margin + 0.16) / 0.065) * a).mean(0)
            est = est * agreement.clamp_min(0.04)
        weights = (torch.exp(-0.5 * (l / 0.08).square()) + 0.05) * a
        color = (pixel[:, :3] * weights).sum(0) / weights.sum(0).clamp_min(0.01)
        field = torch.cat([color, est.amax(0)], 0)
        fields.append(field.T.reshape(1, len(slab), side, side, 4))
    return torch.cat(fields, 1)
