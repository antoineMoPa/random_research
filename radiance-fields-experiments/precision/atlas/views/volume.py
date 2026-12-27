"""Learn a shared 64³ surface before synthesizing the three views.

Density and surface color are supervised in an upright, source-relative frame.
The teacher mesh and its poses only enter training targets.
"""

import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from .common import SEED, BG, block, up, train, quality, tensors
from ..direct import conv
from ..scenes import basis, draw, load
from ..native import read
from ..depth import load_depth


def paired(ids):
    items = [read(k) for k in ids]
    pts = []
    for i, (idx, rgba, _, _) in enumerate(items):
        xyz = np.stack((idx // 16384, idx // 128 % 128, idx % 128), 1).astype("uint8")
        pts.append(np.column_stack([xyz, rgba, np.full(len(idx), i, np.uint8)]))
    return np.concatenate(pts), np.stack([v for _, _, v, _ in items]), np.stack([c for _, _, _, c in items])


def point_batch(ids):
    pts = [load(k) for k in ids]
    return (
        np.concatenate([np.column_stack([p, np.full(len(p), i, np.uint8)]) for i, p in enumerate(pts)]),
        None,
        len(ids),
    )


def data_batch(data, i, n=2):
    pts, images, cam = data
    rng = np.random.default_rng(SEED + 8543 + i)
    points = torch.as_tensor(pts, device="cuda")
    owner = points[:, -1].long()
    if images is None:
        b = cam
        yaw = rng.uniform(0, 360, b)
        pitch = rng.uniform(-28, 58, b)
        extra = rng.choice([65, -65, 180], (b, n))
        offset = extra + rng.normal(0, 20, (b, n))
        angles = np.stack(
            [
                np.column_stack([yaw, yaw[:, None] + offset]),
                np.column_stack([pitch, rng.uniform(-15, 43, (b, n))]),
            ],
            -1,
        )
        cams = torch.as_tensor(angles, device="cuda", dtype=torch.float32)
        color, layers = draw(points[:, :7], cams, 256, owner, layers=True)
        views = torch.cat([color, layers[..., 2:]], -1).movedim(-1, 2)
    else:
        images, cameras = tensors((images, cam))
        b = len(images)
        perm = np.argsort(rng.random((b, 5)), axis=1)
        if i % 4 == 0:
            perm[:, 0] = 0
            perm[:, 1:] = np.argsort(rng.random((b, 4)), axis=1) + 1
        row = torch.arange(b, device=points.device)[:, None]
        chosen = torch.as_tensor(perm[:, : n + 1], device=points.device)
        views = images[row, chosen]
        cams = cameras[row, chosen]
    source = cams[:, 0].clone()
    source[:, 1] += source.new_tensor(rng.normal(0, rng.choice([1.0, 4.0, 10.0]), b))
    # Canonical frame points toward the source azimuth at elevation zero.
    rot = basis(torch.stack([source[:, 0], torch.zeros_like(source[:, 0])], 1))
    pos = (rot[owner] @ (points[:, :3].float() / 63.5 - 1).unsqueeze(-1)).squeeze(-1)
    indices = ((pos / 2.16 + 0.5) * 64).long().clamp(0, 63)
    x, y, z = indices.unbind(-1)
    idx = owner * 64**3 + z * 4096 + y * 64 + x
    teacher = torch.zeros(b * 64**3, 4, device=points.device)
    teacher.index_add_(0, idx, torch.cat([points[:, 3:6].float() / 255, torch.ones_like(pos[:, :1])], 1))
    teacher = (teacher / teacher[:, 3:].clamp_min(1)).view(b, 64, 64, 64, 4).movedim(-1, 1)
    return views[:, 0, :3], source, cams[:, 1:], views[:, 1:].flatten(0, 1), teacher


def join(a, b):
    return torch.cat([a, F.interpolate(b, size=a.shape[2:], mode="nearest")], 1)


class Surface(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(block(10, 32), block(32, 48, 2))
        self.full = nn.Sequential(block(48, 64, 2), block(64, 96, 2), block(96, 96))
        self.embed = nn.Sequential(block(144, 48), nn.Conv2d(48, 16, 1))
        self.hi = nn.Sequential(nn.Conv3d(32, 16, 1), nn.SiLU(), conv(16, 16))
        self.mid = nn.Sequential(conv(16, 32, 2), conv(32, 32))
        self.low = nn.Sequential(conv(32, 64, 2), conv(64, 64))
        self.deep = nn.Sequential(conv(64, 96, 2), conv(96, 96), conv(96, 64))
        self.up1 = nn.Sequential(conv(128, 64), conv(64, 32))
        self.up2 = nn.Sequential(conv(64, 48), conv(48, 24))
        self.up3 = nn.Sequential(conv(40, 24), conv(24, 16), nn.Conv3d(16, 12, 1))
        t = (torch.arange(64) + 0.5) / 32 - 1
        z, y, x = torch.meshgrid(t, t, t, indexing="ij")
        self.register_buffer("xyz", torch.stack([x, y, z]).view(1, 3, -1), persistent=False)

    def forward(self, rgb, source, depth):
        ranges, dev = depth(rgb.movedim(1, -1), source)
        fg = ((rgb - rgb.new_tensor(BG)[None, :, None, None]).abs().amax(1, keepdim=True) * 25).clamp_max(1)
        image = F.avg_pool2d(torch.cat([rgb, fg], 1), 2)
        elev = torch.deg2rad(source[:, 1])
        trig = torch.stack([elev.sin(), elev.cos()], 1)
        x = torch.cat([image, ranges, dev, trig[:, :, None, None].expand(-1, -1, 128, 128)], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=rgb.is_cuda):
            high = self.first(x.contiguous(memory_format=torch.channels_last))
            feat = self.embed(join(high, self.full(high))).float()
        rot = basis(source) @ basis(source * source.new_tensor([1.0, 0.0])).transpose(1, 2)
        projected = rot @ self.xyz
        uv = projected[:, :2].transpose(1, 2).unsqueeze(2)

        def sample(im):
            return F.grid_sample(im, uv, align_corners=False).squeeze(-1)

        color, limits, sigma = sample(torch.cat([image, ranges, dev], 1)).split([4, 2, 2], 1)
        d = projected[:, 2:] * 1.08
        delta = (d - limits) / (sigma + 0.03)
        v = torch.cat(
            [
                sample(feat),
                color,
                sigma,
                delta.tanh(),
                torch.exp(-delta.square()),
                self.xyz.expand(len(rgb), -1, -1),
                d,
                trig[:, :, None].expand(-1, -1, 64**3),
            ],
            1,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=rgb.is_cuda):
            a = self.hi(v.view(len(rgb), 32, 64, 64, 64).contiguous(memory_format=torch.channels_last_3d))
            b = self.mid(a)
            c = self.low(b)
            field = self.up3(join(a, self.up2(join(b, self.up1(join(c, self.deep(c))))))).float()
        raw = field[:, :3].sigmoid()
        gate = field[:, 4:5].sigmoid() * color[:, 3:].view_as(field[:, 3:4])
        rgb3 = torch.lerp(raw, color[:, :3].view_as(raw), gate)
        alpha = (field[:, 3:4] - 4.5).sigmoid()
        return torch.cat([rgb3, alpha, field[:, 5:]], 1)


def march(field, source, target, xyz):
    b, n = target.shape[:2]
    rot = basis(target) @ basis(source * source.new_tensor([1.0, 0.0])).transpose(1, 2)[:, None]
    grid = (xyz.transpose(1, 2) @ rot).reshape(b, n * 64, 64, 64, 3)
    # Interpolate premultiplied samples, with no density outside the cube.
    a = field[:, 3:4]
    feat = torch.cat([field[:, :3], field[:, 4:]], 1)
    packed = F.grid_sample(torch.cat([a, a * feat], 1), grid, align_corners=False)
    packed = packed.reshape(b, 11, n, 64, 64, 64).transpose(1, 2).flatten(0, 1)
    cum = (1 - packed[:, :1].clamp_max(0.99999)).cumprod(2)
    trans = F.pad(cum[:, :, :-1], (0, 0, 0, 0, 1, 0), value=1.0)
    values = (packed * trans).sum(2)
    alpha = values[:, :1]
    color = values[:, 1:4] + (1 - alpha) * field.new_tensor(BG)[None, :, None, None]
    direction = rot.reshape(b * n, 9, 1, 1).expand(-1, -1, 64, 64)
    return torch.cat([color, alpha, values[:, 4:], direction], 1)


class Scene(nn.Module):
    def __init__(self):
        super().__init__()
        self.surface = Surface()
        self.start = block(20, 48)
        self.context = nn.Sequential(block(48, 80, 2), block(80, 96), block(96, 64))
        self.merge = nn.Sequential(
            block(112, 64), up(64, 32), block(32, 32), nn.Conv2d(32, 16, 3, padding=1), nn.PixelShuffle(2)
        )

    def encode(self, rgb, source, target, depth):
        field = self.surface(rgb, source, depth)
        info = march(field, source, target, self.surface.xyz)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=rgb.is_cuda):
            x = self.start(info.contiguous(memory_format=torch.channels_last))
            z = self.context(x)
        return field, info, x, z

    def features(self, rgb, source, target, depth):
        field, info, x, z = self.encode(rgb, source, target, depth)
        return torch.cat([info[:, :11], join(x, z).float()], 1), field

    def forward(self, rgb, source, target, depth):
        field, info, x, z = self.encode(rgb, source, target, depth)
        return z, self.decode(info, x, z), info[:, :4], field

    def decode(self, info, x, z):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=info.is_cuda):
            residual = self.merge(join(x, z)).float()
        aq = info[:, 3:4]
        bg = info.new_tensor(BG)[None, :, None, None]
        color = (info[:, :3] - (1 - aq) * bg) / aq.clamp_min(0.015)
        base = F.interpolate(torch.cat([color, aq], 1), scale_factor=4, mode="bilinear", align_corners=False)
        out = (torch.logit(base.clamp(0.01, 0.99)) + residual).sigmoid()
        return torch.cat([torch.lerp(bg, out[:, :3], out[:, 3:]), out[:, 3:]], 1)


def objective(depth):
    def loss(net, data, i):
        rgb, source, target, truth, teacher = data_batch(data, i)
        _, out, coarse, field = net(rgb, source, target, depth)
        err = quality(out, truth)
        low = quality(coarse, F.avg_pool2d(truth, 4))
        a = teacher[:, 3:]
        est = field[:, 3:4]
        area = a.sum().clamp_min(10)
        color = ((teacher[:, :3] - field[:, :3]).abs() * a).sum() / (3 * area)
        density = F.binary_cross_entropy(est, a, weight=1 + 1.5 * a, reduction="sum") / area
        value = (
            err @ err.new_tensor([4.0, 1.25, 1.5])
            + low @ low.new_tensor([1.0, 0.65, 0.2])
            + color * 2
            + density * 0.21
        )
        return value, torch.cat([err, color[None], density[None]])

    return loss


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.39)
    torch.manual_seed(SEED)
    train("surface", Scene(), objective(load_depth()), 5, 2, 0.00055, read=paired)
