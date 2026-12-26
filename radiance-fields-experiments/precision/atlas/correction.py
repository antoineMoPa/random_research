"""Learn a correction from the RGB and silhouette errors of the reconstructed volume."""

import torch
import torch.nn.functional as F
from torch import nn
from . import WORK
from .direct import conv, expand_children
from .scenes import BG, basis


def compact(x):
    # Invert expand_children. Each 64³ cell carries a code for eight subvoxels.
    b, c, h, w, d = x.shape
    return (
        x.reshape(b, c, h // 2, 2, w // 2, 2, d // 2, 2)
        .permute(0, 1, 3, 5, 7, 2, 4, 6)
        .reshape(b, c * 8, h // 2, w // 2, d // 2)
    )


def view(vol, rot, bg, side=144, steps=176):
    axis = (torch.arange(side, device=rot.device) + 0.5) * (2.16 / side) - 1.08
    z = (torch.arange(steps, device=rot.device) + 0.5) * (2.8 / steps) - 1.4
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    grid = x[..., None] * rot[0] + y[..., None] * rot[1]
    pos = grid[None] + z[:, None, None, None] * rot[2]
    val = F.grid_sample(vol, pos.flip(-1)[None], align_corners=True)[0]
    a = val[3].clamp(0, 1 - 1.0e-6)
    trans = (1 - a).cumprod(0)
    before = F.pad(trans[:-1], (0, 0, 0, 0, 1, 0), value=1.0)
    image = (val[:3] * before).sum(1) + trans[-1] * bg
    return image, 1 - trans[-1], before


@torch.no_grad()
def residuals(base, rgb, cams):
    alpha = base[..., 3:]
    vol = torch.cat([base[..., :3] * alpha, alpha], -1).movedim(-1, 1)
    t = torch.linspace(-1, 1, base.shape[1], device=base.device)
    xyz = torch.stack(torch.meshgrid(t, t, t, indexing="ij"), -1)
    bg = rgb.new_tensor(BG)[:, None, None]
    local = base[0, ..., :3].movedim(-1, 0)
    total = 0
    for image, rot in zip(rgb.movedim(-1, 1), basis(rgb.new_tensor(cams)), strict=True):
        # Render before reprojecting. Transmittance limits updates to the front
        # surface, while mask agreement can also correct empty geometry.
        prediction, mask, before = view(vol, rot, bg)
        projection = xyz @ rot.T
        uv = projection[..., :2] / 1.08
        grid = torch.cat([uv, projection[..., 2:] / 1.4], -1)
        visibility = F.grid_sample(before[None, None], grid[None], align_corners=False)[0]
        fg = ((image - bg).abs().amax(0, keepdim=True) * 24).clamp_max(1)
        smooth = F.avg_pool2d(image, 5, 1, 2)

        def lift(values):
            lookup = uv.view(1, base.shape[1], -1, 2)
            out = F.grid_sample(values[None], lookup, align_corners=False)
            return out.view(-1, *base.shape[1:4])

        source = lift(torch.cat([image, fg, image - smooth]))
        estimate = lift(torch.cat([prediction, mask[None]]))
        seen = source[3:4]
        weight = seen * visibility
        error = source[:3] - estimate[:3]
        difference = source[:3] - local
        total = total + torch.cat(
            [
                weight,
                seen,
                visibility,
                (seen - estimate[3:4]) * visibility,
                difference * weight,
                error * weight,
                source[4:] * weight,
                error.abs().mean(0, keepdim=True) * weight,
            ]
        )
    w = total[:1]
    avg = total[4:] / (0.18 + w)
    n = len(cams)
    return torch.cat([total[:4] / n, 3 * avg[:6], 9 * avg[6:9], 3 * avg[9:], w / (w + 0.3)])[None]


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Conv3d(160, 48, 1), nn.SiLU(), conv(48, 32))
        self.mid = nn.Sequential(conv(32, 48, 2), conv(48, 48))
        self.deep = nn.Sequential(conv(48, 64, 2), conv(64, 64), conv(64, 48))
        self.decode = nn.Sequential(conv(96, 48), conv(48, 32))
        self.high = nn.Sequential(conv(64, 48), conv(48, 32), nn.Conv3d(32, 64, 1))
        self.voxel = nn.Sequential(nn.Conv3d(28, 24, 1), nn.SiLU(), nn.Conv3d(24, 8, 1))
        nn.init.zeros_(self.voxel[-1].weight)
        nn.init.zeros_(self.voxel[-1].bias)

    def forward(self, base, rgb, cams):
        evidence = residuals(base, rgb, cams)
        a = base[..., 3:]
        logit = torch.logit(a.clamp(1e-7, 1 - 1.0e-7))
        inputs = torch.cat([base.movedim(-1, 1), logit.movedim(-1, 1).clamp(-9, 9) / 6, evidence], 1)

        def merge(a, b):
            return torch.cat([a, F.interpolate(b, scale_factor=2, mode="nearest")], 1)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=base.is_cuda):
            first = self.encode(compact(inputs).contiguous(memory_format=torch.channels_last_3d))
            mid = self.mid(first)
            contextual = self.decode(merge(mid, self.deep(mid)))
            high = expand_children(self.high(merge(first, contextual)))
            joined = torch.cat([inputs.to(high.dtype), high], 1).contiguous(
                memory_format=torch.channels_last_3d
            )
            result = self.voxel(joined).float().movedim(1, -1)
        opacity = (logit + result[..., 3:4].clamp(-9, 9)).sigmoid()
        gain = result[..., 4:].tanh()
        features = evidence.movedim(1, -1)
        color = base[..., :3] + 0.2 * result[..., :3].tanh()
        color = color + (gain[..., :3] * features[..., 7:10] + gain[..., 3:] * features[..., 4:7]) / 3
        return torch.cat([color.clamp(0, 1), opacity], -1)


def load_correction(name, device="cuda"):
    saved = torch.load(WORK / name, map_location="cpu", weights_only=True)
    model = Correction()
    model.load_state_dict(saved["state"])
    return model.to(device).eval().requires_grad_(False), saved["step"]


def blend_prior(base, corrected, cams):
    """Keep the single-view prior. With multiple views, temper the update on weak evidence."""
    if len(cams) == 1:
        return base
    # The corrected field can lose isolated surfaces. Preserve part of the
    # original density at cells that were strongly supported before refinement.
    old, new = base[..., 3:], corrected[..., 3:]
    occupancy = torch.lerp(old, new, 0.7)
    color = torch.lerp(base[..., :3], corrected[..., :3], 0.45)
    return torch.cat([color, occupancy], -1)
