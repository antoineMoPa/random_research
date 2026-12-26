"""Learn visibility and color on a fixed voxel field, with no opacity updates."""

import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F
from compact_geometry import depth_target
from . import WORK
from .scenes import BG, basis


def context(field):
    alpha = field[..., 3:]
    premul = torch.cat([field[..., :3] * alpha, alpha], -1).movedim(-1, 1)
    local = F.avg_pool3d(premul, 3, 1, 1).movedim(1, -1)
    smooth = local[..., :3] / local[..., 3:].clamp_min(1e-5)
    return torch.cat([field, (field[..., :3] - smooth) * 6, local[..., 3:]], -1).reshape(-1, 8)


def descriptors(field, rgb, cams):
    image = rgb.movedim(-1, 1)
    fg = ((image - image.new_tensor(BG)[None, :, None, None]).abs().amax(1, keepdim=True) * 25).clamp_max(1.0)
    mean = F.avg_pool2d(image, 7, 1, 3)
    support = F.avg_pool2d(fg, 7, 1, 3)
    # The front surface of the *final* 128³ prediction gives a visibility cue.
    depths = torch.stack([depth_target(field, c, side=128, steps=128)[0] for c in cams]).movedim(-1, 1)
    return torch.cat([image, (image - mean) * 6, fg, support], 1), depths, basis(rgb.new_tensor(cams))


def project(features, index, local, side):
    planes, depths, rot = features
    xyz = (
        torch.stack([index // (side * side), index // side % side, index % side], 0) * (2.0 / (side - 1)) - 1
    )
    camera = rot @ xyz
    grid = (camera[:, :2].transpose(1, 2) / 1.08).unsqueeze(2)

    def sample(x):
        return F.grid_sample(x, grid, align_corners=False).squeeze(-1).transpose(1, 2)

    visible = sample(planes)
    depth = sample(depths)
    offset = camera[:, 2:3].transpose(1, 2) - (depth[..., :1] - 0.5) * (2 * math.sqrt(3))
    diff = visible[..., :3] - local[None, :, :3]
    facing = rot[:, None, 2].expand(-1, len(index), -1)
    ray = torch.cat(
        [
            visible,
            depth[..., 1:],
            offset,
            (offset * 20).tanh(),
            torch.exp(-600 * offset.square()),
            diff * 4,
            facing,
            local[None].expand(len(rot), -1, -1),
        ],
        -1,
    )
    return ray, diff


class Appearance(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(26, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
        self.weights = nn.Linear(32, 1)
        self.decode = nn.Sequential(
            nn.Linear(72, 48), nn.SiLU(), nn.Linear(48, 16), nn.SiLU(), nn.Linear(16, 6)
        )
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def combine(self, local, ray, diff):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ray.is_cuda):
            z = self.encode(ray)
            logit = self.weights(z).float()
        attn = logit.softmax(0)
        evidence = (z.float() * attn).sum(0)
        pooled = torch.cat([local, evidence, z.float().amax(0)], -1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ray.is_cuda):
            out = self.decode(pooled).float()
        gates = out[:, :3].tanh()
        delta = (attn * diff).sum(0)
        texture = (attn * ray[..., 3:6]).sum(0) / 6
        return (
            local[:, :3]
            + gates[:, :1] * delta
            + gates[:, 1:2] * texture
            + gates[:, 2:3] * local[:, 4:7] / 6
            + 0.15 * out[:, 3:].tanh()
        ).clamp(0, 1)

    def forward(self, field, rgb, cams):
        side = field.shape[1]
        features = descriptors(field, rgb, cams)
        voxels = context(field)
        ids = torch.where(voxels[:, 3] > 0.012)[0]
        chunks = []

        def paint(chunk):
            local = voxels[chunk]
            ray, diff = project(features, chunk, local, side)
            return self.combine(local, ray, diff)

        large = self.training and len(ids) * len(cams) > 950000
        for chunk in ids.split(max(8192, 196608 // len(cams))):
            chunks.append(checkpoint(paint, chunk, use_reentrant=False) if large else paint(chunk))
        color = voxels[:, :3].index_copy(0, ids, torch.cat(chunks))
        return torch.cat([color.view_as(field[..., :3]), field[..., 3:]], -1)


def load_appearance(path, device="cuda", geometry=None):
    saved = torch.load(WORK / path, map_location="cpu", weights_only=True)
    if geometry is not None and saved["geometry"] != geometry:
        raise ValueError("Appearance trained with a different geometry model")
    model = Appearance()
    model.load_state_dict(saved["state"])
    return model.eval().requires_grad_(False).to(device), saved["step"]
