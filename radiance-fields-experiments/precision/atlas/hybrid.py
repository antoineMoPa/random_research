"""Uncertainty-aware fusion of coarse geometry with image-space depth predictions."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from compact_geometry import depth_target
from . import WORK
from .depth import planes, load_depth
from .direct import conv, expand_children
from .scenes import basis
from .refine import load_head


class SurfaceContext(nn.Module):
    def __init__(self):
        super().__init__()
        self.single = nn.Sequential(nn.Conv3d(20, 24, 1), nn.SiLU(), nn.Conv3d(24, 12, 1))
        self.local = nn.Sequential(conv(32, 24), conv(24, 24))
        self.mid = nn.Sequential(conv(24, 32, 2), conv(32, 32))
        self.down = nn.Sequential(conv(32, 48, 2), conv(48, 48))
        self.core = nn.Sequential(conv(48, 64, 2), conv(64, 64), conv(64, 48))
        self.up1 = nn.Sequential(conv(96, 48), conv(48, 32))
        self.up2 = nn.Sequential(conv(64, 32), conv(32, 24))
        self.decode = nn.Sequential(conv(48, 32), conv(32, 32), nn.Conv3d(32, 64, 1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)
        t = torch.linspace(-1, 1, 64)
        self.register_buffer(
            "xyz", torch.stack(torch.meshgrid(t, t, t, indexing="ij")).reshape(3, -1), persistent=False
        )

    def lift(self, coarse, maps, rot, depths):
        n = len(maps)
        pooled = maximum = support = 0
        for i in range(0, n, 3):
            chunk = slice(i, i + 3)
            r = rot[chunk]
            xyz = r @ self.xyz
            grid = (xyz[:, :2] / 1.08).transpose(1, 2).unsqueeze(2)
            values = F.grid_sample(maps[chunk], grid, align_corners=False).squeeze(-1)
            old = F.grid_sample(depths[chunk], grid, align_corners=False).squeeze(-1)
            z = xyz[:, 2:3]
            f = (z - values[:, 4:5]) / (values[:, 6:7] + 0.025)
            b = (values[:, 5:6] - z) / (values[:, 7:8] + 0.025)
            margin = torch.minimum(f, b)
            delta = ((old[:, 0:1] - 0.5) * (2 * math.sqrt(3)) - z) * old[:, 1:2]
            facing = r[:, 2, :, None].expand(-1, -1, 64**3)
            ray = torch.cat(
                [
                    values,
                    f.tanh(),
                    b.tanh(),
                    margin.clamp(-4, 4),
                    torch.exp(-margin.square()),
                    old[:, 1:2],
                    delta,
                    (delta * 10).tanh(),
                    z,
                    facing,
                ],
                1,
            )
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=coarse.is_cuda):
                feat = self.single(
                    ray.reshape(-1, 20, 64, 64, 64).contiguous(memory_format=torch.channels_last_3d)
                )
            feat = feat.float()
            pooled = pooled + feat.sum(0, keepdim=True)
            maximum = (
                feat.amax(0, keepdim=True) if i == 0 else torch.maximum(maximum, feat.amax(0, keepdim=True))
            )
            support = support + values[:, 3:4].sum(0)
        pos = self.xyz.reshape(1, 3, 64, 64, 64)
        return torch.cat(
            [coarse.movedim(-1, 1), pooled / n, maximum, pos, (support / n).reshape(1, 1, 64, 64, 64)], 1
        )

    def forward(self, coarse, maps, rot, depths):
        lifted = self.lift(coarse, maps, rot, depths)

        def skip(a, b):
            return torch.cat([a, F.interpolate(b, scale_factor=2, mode="nearest")], 1)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=coarse.is_cuda):
            a = self.local(lifted.contiguous(memory_format=torch.channels_last_3d))
            b = self.mid(a)
            c = self.down(b)
            d = self.core(c)
            out = self.decode(skip(a, self.up2(skip(b, self.up1(skip(c, d))))))
        return expand_children(out.float())


class Hybrid(nn.Module):
    def __init__(self, device="cuda"):
        super().__init__()
        self.detail = load_head(WORK / "texture.pt", device)[0]
        self.detail.requires_grad_(True)
        self.geometry = SurfaceContext().to(device)
        self.depth = load_depth(device)

    def forward(self, coarse, rgb, cams, depths=None):
        if depths is None:
            depths = torch.stack([depth_target(coarse, c)[0] for c in cams]).movedim(-1, 1)
        with torch.no_grad():
            maps = planes(self.depth, rgb, cams)
        info = self.geometry(coarse, maps, basis(rgb.new_tensor(cams)), depths)
        first = self.detail(coarse, rgb, cams, depths=depths, extra=info[:, :4])
        delta = info[:, 4:].movedim(1, -1)
        corrected = (first[..., :3] + 0.22 * delta[..., :3].tanh()).clamp(0, 1)
        a = torch.logit(first[..., 3:].clamp(1e-7, 1 - 1e-7)) + delta[..., 3:].clamp(-10, 10)
        return torch.cat([corrected, a.sigmoid()], -1)

    def state(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("depth.")}


def load_hybrid(name, device="cuda"):
    saved = torch.load(WORK / name, map_location="cpu", weights_only=True)
    net = Hybrid(device)
    status = net.load_state_dict(saved["state"], strict=False)
    assert not status.unexpected_keys and all(k.startswith("depth.") for k in status.missing_keys)
    return net.eval().requires_grad_(False), saved["step"]
