"""Predict view-space codes via a source-aligned 3D feature volume and differentiable visibility."""

import argparse
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from ..scenes import basis, BG
from ..depth import load_depth
from ..direct import conv
from . import SEED
from .common import block, up, render, quality, train


class Lift(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(block(10, 32, 2), block(32, 48, 2), block(48, 64))
        self.down = nn.Sequential(block(64, 96, 2), block(96, 128, 2), block(128, 128))
        self.project = nn.Sequential(block(192, 96), nn.Conv2d(96, 32, 1))
        self.local = nn.Sequential(nn.Conv3d(40, 24, 1), nn.SiLU(), conv(24, 24))
        self.mid = nn.Sequential(conv(24, 40, 2), conv(40, 40))
        self.core = nn.Sequential(conv(40, 64, 2), conv(64, 64), conv(64, 40))
        self.merge = nn.Sequential(conv(80, 48), conv(48, 24))
        self.out = nn.Sequential(conv(48, 32), conv(32, 24), nn.Conv3d(24, 16, 1))

    def forward(self, rgb, source, depth):
        b = len(rgb)
        ranges, dev = depth(rgb.movedim(1, -1), source)
        bg = rgb.new_tensor(BG)[None, :, None, None]
        fg = ((rgb - bg).abs().amax(1, keepdim=True) * 25).clamp_max(1)
        tilt = torch.deg2rad(source[:, 1])
        attitude = torch.stack([tilt.sin(), tilt.cos()], 1)[:, :, None, None]
        down = F.avg_pool2d(torch.cat([rgb, fg], 1), 2)
        inputs = torch.cat([down, ranges, dev, attitude.expand(-1, -1, 128, 128)], 1)

        def join(a, c):
            return torch.cat([a, F.interpolate(c, size=a.shape[2:], mode="nearest")], 1)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=rgb.is_cuda):
            # Keep a 32² grid aligned with the source image.
            x = self.stem(inputs.contiguous(memory_format=torch.channels_last))
            features = self.project(join(x, self.down(x))).float()
        maps = F.avg_pool2d(down, 4)
        endpoint = F.avg_pool2d(ranges * down[:, 3:], 4) / maps[:, 3:].clamp_min(0.001)
        spread = F.avg_pool2d(dev, 4)
        t = (torch.arange(32, device=rgb.device) + 0.5) * 2.16 / 32 - 1.08
        z = t.view(1, 1, 32, 1, 1).expand(b, 1, -1, 32, 32)
        delta = (z - endpoint.unsqueeze(2)) / (spread.unsqueeze(2) + 0.045)
        volume = torch.cat(
            [
                torch.cat([features, maps], 1).unsqueeze(2).expand(-1, -1, 32, -1, -1),
                delta.tanh(),
                torch.exp(-delta.square()).amax(1, keepdim=True),
                z,
            ],
            1,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=rgb.is_cuda):
            lo = self.local(volume.contiguous(memory_format=torch.channels_last_3d))
            mid = self.mid(lo)
            data = self.out(join(lo, self.merge(join(mid, self.core(mid))))).float()
        return torch.cat([data[:, :1] - 3.0, data[:, 1:]], 1), maps


def project(volume, source, target):
    b, n = target.shape[:2]
    t = (torch.arange(32, device=volume.device) + 0.5) / 16 - 1
    z, y, x = torch.meshgrid(t, t, t, indexing="ij")
    grid = torch.stack([x, y, z], -1).view(1, 1, -1, 3)
    rotate = basis(target) @ basis(source).transpose(-1, -2)[:, None]
    transformed = (grid @ rotate).reshape(b, n * 32, 32, 32, 3)
    # Zero padding must represent vacuum outside the cube.
    field = torch.cat([volume[:, :1].sigmoid(), volume[:, 1:]], 1)
    samples = F.grid_sample(field, transformed, align_corners=False)
    sample = samples.reshape(b, 16, n, 32, 32, 32).transpose(1, 2).flatten(0, 1)
    alpha = sample[:, :1].clamp(0, 1 - 1e-6)
    trans = (1 - alpha).cumprod(2)
    weights = F.pad(trans[:, :, :-1], (0, 0, 0, 0, 1, 0), value=1.0) * alpha
    feat = (sample[:, 1:] * weights).sum(2)
    mask = 1 - trans[:, :, -1]
    expected = (weights * z).sum(2)
    direction = rotate.reshape(b * n, 9, 1, 1).expand(-1, -1, 32, 32)
    return torch.cat([feat, mask, expected, direction], 1)


class Generator(nn.Module):
    def __init__(self, latent):
        super().__init__()
        self.latent = latent
        self.lift = Lift()
        self.head = nn.Sequential(block(26, 96), block(96, 64), nn.Conv2d(64, 16, 1))
        if not latent:
            self.rgb = nn.Sequential(
                block(16, 64), up(64, 48), up(48, 32), nn.Conv2d(32, 16, 3, padding=1), nn.PixelShuffle(2)
            )

    def forward(self, rgb, source, target, depth):
        volume, _ = self.lift(rgb, source, depth)
        info = project(volume, source, target)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=rgb.is_cuda):
            z = self.head(info.contiguous(memory_format=torch.channels_last)).float().tanh()
            out = None if self.latent else render(self.rgb(z).float())
        return z, out, info[:, 15:16], volume


def batches(data, step):
    from .common import tensors

    images, cameras = tensors(data)
    b = len(images)
    rng = np.random.default_rng(SEED + 943 + step)
    perm = np.argsort(rng.random((b, 5)), axis=1)
    if step % 3 == 0:
        perm = np.broadcast_to(np.arange(5), (b, 5)).copy()
    row = torch.arange(b, device=images.device)[:, None]
    chosen = torch.as_tensor(perm[:, :4], device=images.device)
    views = images[row, chosen]
    cams = cameras[row, chosen]
    source = cams[:, 0].clone()
    source[:, 1] += source.new_tensor(rng.normal(0, rng.choice([1.0, 4.0, 9.0]), b))
    return views[:, 0, :3], source, cams[:, 1:], views[:, 1:].flatten(0, 1)


def objective(depth, codec):
    def loss(net, data, i):
        rgb, source, target, truth = batches(data, i)
        z, out, alpha, volume = net(rgb, source, target, depth)
        if net.latent:
            out = codec.decode(z)
            with torch.no_grad():
                code = codec.encode(truth[:, :3])
            importance = 0.15 + F.avg_pool2d(truth[:, 3:], 8)
            align = ((z - code).abs().mean(1, keepdim=True) * importance).sum() / importance.sum()
        else:
            align = z.new_zeros(())
        err = quality(out, truth)
        a = F.avg_pool2d(truth[:, 3:], 8)
        silhouette = (alpha - a).abs().sum() / a.sum().clamp_min(10)
        value = err @ err.new_tensor([4.0, 1.4, 1.5]) + 1.3 * align + 1.3 * silhouette
        return value, torch.cat([err, align[None], silhouette[None]])

    return loss


def run(latent, limit):
    from .codec import codec

    torch.cuda.set_per_process_memory_fraction(0.39)
    torch.manual_seed(SEED)
    net = Generator(latent)
    depth = load_depth()
    auto = codec() if latent else None
    train("latent" if latent else "rgb", net, objective(depth, auto), 6, 4, 0.00065, limit=limit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--latent", action="store_true")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    run(args.latent, args.limit)
