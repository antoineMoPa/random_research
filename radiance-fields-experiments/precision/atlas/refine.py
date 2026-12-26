"""A 256px image encoder and a full-resolution, tiled 128³ conditional decoder."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from compact_geometry import depth_target
from precision.scaleup import resize_field
from .scenes import basis, BG


class Atlas128(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(7, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 4, 1),
        )
        self.context = nn.Sequential(
            nn.Conv3d(4, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv3d(16, 16, 3, dilation=2, padding=2),
            nn.SiLU(),
            nn.Conv3d(16, 4, 1),
        )
        self.local = nn.Sequential(
            nn.Conv3d(32, 16, 1),
            nn.SiLU(),
            nn.Conv3d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv3d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv3d(16, 5, 1),
        )
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)

    def planes(self, rgb):
        x = rgb.movedim(-1, 1)
        foreground = ((x - x.new_tensor(BG)[None, :, None, None]).abs().amax(1, keepdim=True) * 40).clamp_max(
            1
        )
        high = x - F.avg_pool2d(x, 5, 1, 2)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            feat = self.image(torch.cat((x, high, foreground), 1))
        return torch.cat((x, foreground, feat.float()), 1)

    def slab(self, base, context, planes, depths, rot, lo, hi):
        # The halo covers both 3x3x3 convolutions. Recompute activations on backward.
        n = 128
        start, end = max(0, lo - 2), min(n, hi + 2)
        t = torch.linspace(-1, 1, n, device=base.device)
        xyz = torch.stack(torch.meshgrid(t[start:end], t, t, indexing="ij"), 0).reshape(3, -1)
        v = rot.shape[0]
        weighted = total = average = minimum = direction = 0
        # Bound GPU memory even with twelve inputs. Preserve gradients to the image CNN.
        for i in range(0, v, 3):
            cam = rot[i : i + 3]
            coords = cam @ xyz
            grid = coords[:, :2].transpose(1, 2).unsqueeze(2) / 1.08
            feat = F.grid_sample(planes[i : i + 3], grid, align_corners=False).squeeze(-1)
            depth = F.grid_sample(depths[i : i + 3], grid, align_corners=False).squeeze(-1)
            delta = coords[:, 2] / (2 * math.sqrt(3)) + 0.5 - depth[:, 0]
            mask = feat[:, 3:4]
            w = (depth[:, 1] * torch.exp(-delta.square() / 0.00085))[:, None] * mask
            weighted = weighted + (feat * w).sum(0)
            total = total + w.sum(0)
            average = average + feat.sum(0)
            m = feat[:, :4].amin(0)
            minimum = m if i == 0 else torch.minimum(minimum, m)
            direction = direction + cam[:, 2].T @ w.squeeze(1)
        close = weighted / total.clamp_min(0.05)
        fused = torch.cat([close, average / v, minimum, direction / v, total / v], 0)
        fused = fused.reshape(1, 24, end - start, n, n)
        x = base[:, start:end].movedim(-1, 1)
        features = torch.cat((x, context[:, :, start:end], fused), 1)
        with torch.autocast(base.device.type, dtype=torch.bfloat16, enabled=base.is_cuda):
            out = self.local(features.contiguous(memory_format=torch.channels_last_3d))
        out = out.movedim(1, -1).float()
        # Explicit color skip keeps high-frequency observations through the bottleneck.
        gate = out[..., 4:].sigmoid() * total.reshape(1, end - start, n, n, 1).clamp_max(1)
        color = torch.lerp(x[:, :3].movedim(1, -1), fused[:, :3].movedim(1, -1), gate)
        color = (color + 0.4 * out[..., :3].tanh()).clamp(0, 1)
        alpha = x[:, 3:].movedim(1, -1)
        logits = torch.logit(alpha * 0.9996 + 0.0002) + out[..., 3:4].clamp(-18, 18)
        result = torch.cat((color, logits.sigmoid()), -1)
        return result[:, lo - start : hi - start].contiguous()

    def forward(self, coarse, rgb, cams, tile=24, depths=None, extra=None):
        if depths is None:
            depths = torch.stack([depth_target(coarse, c)[0] for c in cams]).movedim(-1, 1)
        base = resize_field(coarse, 128)
        planes = self.planes(rgb)
        rot = basis(rgb.new_tensor(cams))
        context = self.context(coarse.movedim(-1, 1))
        context = F.interpolate(context, size=(128,) * 3, mode="trilinear", align_corners=True)
        if extra is not None:
            context = context + extra
        parts = []
        for lo in range(0, 128, tile):
            args = (base, context, planes, depths, rot, lo, min(128, lo + tile))
            if self.training and torch.is_grad_enabled():
                parts.append(checkpoint(self.slab, *args, use_reentrant=True, preserve_rng_state=False))
            else:
                parts.append(self.slab(*args))
        return torch.cat(parts, 1)


def loss_terms(field, truth, camera):
    from radiance_cycle.core import render_field

    a = truth[..., 3]
    p = field[..., 3].clamp(1e-7, 1 - 1e-7)
    mass = a.sum().clamp_min(1024)
    # A thin patch receives extra weight when supported by its in-plane neighbors.
    support = F.avg_pool3d(a[:, None], 3, 1, 1)[:, 0]
    sheet = ((support > 0.21) & (support < 0.49)).float() * a
    bce = (F.binary_cross_entropy(p, a, reduction="none") * (1 + 0.5 * sheet)).sum() / mass
    overlap = 1 - (2 * (p * a).sum()) / (a.sum() + p.sum()).clamp_min(1)
    color = ((field[..., :3] - truth[..., :3]).abs().mean(-1) * a).sum() / mass

    def render(x):
        return render_field(x, *camera, side=64, steps=144, alpha_aware=True, return_alpha=True)

    rgb, alpha = render(field)
    target, mask = render(truth)
    norm = mask.sum().clamp_min(32)
    image = ((rgb - target).abs().mean(-1) * mask).sum() / norm
    silhouette = (alpha - mask).abs().sum() / norm
    residual = (rgb - target).movedim(-1, 1)
    high = (residual - F.avg_pool2d(residual, 3, 1, 1)).abs().mean(1)
    texture = (high * mask).sum() / norm
    return torch.stack((bce, overlap, color, image, silhouette, texture))


def loss(terms):
    return terms @ terms.new_tensor([0.55, 2.0, 4.0, 4.0, 1.25, 2.0])


def load_head(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    head = Atlas128()
    head.load_state_dict(saved["state"])
    return head.to(device).eval().requires_grad_(False), saved["step"]
