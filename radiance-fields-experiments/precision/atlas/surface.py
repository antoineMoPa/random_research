"""Concentrate opacity inside each coarse cell without changing its integrated density."""

import torch


def sharpen(field, exponent=3.0):
    # Stable normalization over the eight children of each parent. Thin sheets
    # concentrate in one layer, diffuse opacity with no preferred direction stays diffuse.
    a = field[..., 3]
    n = a.shape[1] // 2
    density = -torch.log1p(-a.clamp_max(1 - 1e-6))
    blocks = density.reshape(1, n, 2, n, 2, n, 2)
    axes = (2, 4, 6)
    weights = blocks.pow(exponent)
    concentration = blocks.sum(axes, keepdim=True) / weights.sum(axes, keepdim=True).clamp_min(1e-30)
    output = (weights * concentration).reshape_as(a)
    return torch.cat([field[..., :3], -torch.expm1(-output[..., None])], -1)


def preserve(coarse, field, single=False):
    """Anchor each confident coarse surface point to one nearby subvoxel.

    Choose the strongest child rather than copying a block into the high-resolution
    output. Retain a smooth coarse density prior for the depth-ambiguous single view.
    """
    import torch.nn.functional as F
    from precision.scaleup import resize_field

    parent = coarse[..., 3]
    a = field[..., 3]
    rgb = field[..., :3]
    if single:
        prior = resize_field(coarse, 128)
        a = torch.lerp(a, prior[..., 3], 0.65)
        rgb = torch.lerp(rgb, prior[..., :3], 0.25)
    # Ties favor the child closest to the align_corners parent coordinate.
    t = torch.arange(128, device=a.device, dtype=a.dtype)
    d = (t - (t // 2) * 127 / 63).square()
    distance = d[:, None, None] + d[None, :, None] + d[None, None, :]
    rank = a - 0.025 * distance
    _, idx = F.max_pool3d(rank[:, None], 2, return_indices=True)
    # Blocks do not overlap, so each target index occurs exactly once.
    restored = torch.zeros(a.numel(), device=a.device, dtype=a.dtype)
    restored.scatter_(0, idx.flatten(), parent.flatten())
    restored = restored.view_as(a)
    alpha = torch.maximum(a, restored * restored.clamp(max=0.5) * 2)
    return torch.cat([rgb, alpha[..., None]], -1)


def carve(field, rgb, cams):
    """Suppress inconsistent rays while allowing uncertainty in estimated cameras."""
    from torch.nn import functional as F
    from .scenes import basis, BG, RIG

    exact = tuple(map(tuple, cams)) == RIG
    if not exact and len(cams) > 1:
        # An uncalibrated collection can have outliers. Skip rigid carving.
        return field
    side = field.shape[1]
    mask = ((rgb - rgb.new_tensor(BG)).abs().amax(-1) > 0.03).float()[:, None]
    mask = F.avg_pool2d(F.max_pool2d(mask, 5, 1, 2), 5, 1, 2)
    rot = basis(rgb.new_tensor(cams))
    t = torch.linspace(-1, 1, side, device=rgb.device)
    blocks = []
    for slab in t.split(24):
        xyz = torch.stack(torch.meshgrid(slab, t, t, indexing="ij"), 0).reshape(3, -1)
        grid = (rot[:, :2] @ xyz).transpose(1, 2).unsqueeze(2) / 1.08
        support = F.grid_sample(mask, grid, align_corners=False).amin(0)
        blocks.append(support.reshape(-1, side, side))
    support = torch.cat(blocks)
    opacity = field[..., 3] * (0.03 + 0.97 * support)
    return torch.cat([field[..., :3], opacity[..., None]], -1)
