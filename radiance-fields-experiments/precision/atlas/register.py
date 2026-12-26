"""Orthographic registration using epipolar extrema, color and silhouette consistency."""

import math
import torch
from torch.nn import functional as F
from .scenes import BG, basis, RIG
from .pose import predict, YAW, PITCH


def foreground(rgb, side):
    rgb = F.adaptive_avg_pool2d(rgb.movedim(-1, 1), side)
    mask = (rgb - rgb.new_tensor(BG)[None, :, None, None]).abs().amax(1) > 0.029
    return rgb, mask


def extrema(images):
    # The shared direction perpendicular to both optical axes is observable in
    # both images. Precompute the support of each silhouette at every degree.
    n = len(images)
    rgb, mask = foreground(images, 96)
    axis = (torch.arange(96, device=images.device) + 0.5) * 2 / 96 - 1
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    theta = torch.arange(360, device=images.device) * math.pi / 180
    flat = torch.stack([x, y], -1).reshape(-1, 2)
    proj = flat @ torch.stack([theta.cos(), theta.sin()])
    return torch.stack([proj.masked_fill(~m.flatten()[:, None], -1).amax(0) for m in mask])


def pair_scores(angles, support, i, j, pitch, relative):
    axes = basis(angles)
    a, b = axes[:, i], axes[:, j]
    common = torch.linalg.cross(a[:, :, 2], b[:, :, 2])

    def index(frame):
        xy = (frame[:, :, :2] * common[:, :, None]).sum(-1)
        return torch.rad2deg(torch.atan2(xy[..., 1], xy[..., 0])).round().long() % 360

    ai, bi = index(a), index(b)

    def delta(d):
        return (support[i, (ai + d) % 360] - support[j, (bi + d) % 360]).abs()

    mismatch = (delta(0) + delta(180)) * 0.5
    # An identical camera pair has no unique common line. Penalize a collapse.
    parallel = common.square().sum(-1) < 0.001
    mismatch = torch.where(parallel, 0.12, mismatch)
    az, el = angles.unbind(-1)
    k = ((az[:, j] - az[:, i]) / 10).round().long() % YAW
    pose = relative[i, j, k] + relative[j, i, (-k) % YAW]
    elev = pitch[
        torch.arange(angles.shape[1], device=angles.device),
        ((el + 50) / 5).round().long().clamp(0, PITCH - 1),
    ]
    return (mismatch.clamp_max(0.35) * 29 - 0.16 * pose).mean(-1) - 0.2 * elev.mean(-1)


def pixels(images, seed, count=128):
    # Draw the same foreground samples for every rotation hypothesis.
    rgb, mask = foreground(images, 80)
    n = len(images)
    ids = (torch.rand((n, count), device=images.device, generator=seed) * mask.sum((1, 2))[:, None]).long()
    idx = torch.searchsorted(mask.flatten(1).int().cumsum(1), ids + 1).clamp_max(80**2 - 1)
    xy = ((torch.stack([idx % 80, idx // 80], -1).float() + 0.5) * 2 / 80 - 1) * 1.08
    colors = rgb.flatten(2).transpose(1, 2)[torch.arange(n, device=images.device)[:, None], idx]
    maps = torch.cat([F.avg_pool2d(rgb, 3, 1, 1), F.max_pool2d(mask[:, None].float(), 3, 1, 1)], 1)
    return xy, colors, maps


def consistency(angles, data):
    # Each observed foreground pixel must admit at least one depth at which
    # it projects inside every other silhouette. Softly reward matching colors.
    xy, colors, maps = data
    b, n = angles.shape[:2]
    r = basis(angles)
    z = torch.linspace(-1, 1, 48, device=xy.device)
    cost = angles.new_zeros(b)
    for i in range(n):
        origins = xy[i] @ r[:, i, :2]
        xyz = origins[:, :, None, :] + r[:, i, None, None, 2] * z[None, None, :, None]
        projected = (xyz.reshape(b, 1, -1, 3) @ r[:, :, :2].transpose(-1, -2)) / 1.08
        grid = projected.transpose(0, 1).reshape(n, b, -1, 2)
        val = F.grid_sample(maps, grid, align_corners=False).reshape(n, 4, b, -1, len(z))
        inside = val[:, 3]
        error = (val[:, :3] - colors[i].T[None, :, None, :, None]).abs().mean(1).clamp_max(0.25)
        per_depth = ((1 - inside) + error * 1.5).sum(0) / (n - 1)
        cost += per_depth.amin(-1).mean(-1)
    return cost / n


@torch.inference_mode()
def register(net, rgb):
    ids, cams = predict(net, rgb)
    if len(ids) < 2 or tuple(cams) == RIG:
        return ids, cams
    images = rgb[ids]
    pitch, _, rel = net(images[None])
    device = images.device
    rng = torch.Generator(device=device).manual_seed(1234)
    n = len(ids)
    i, j = torch.triu_indices(n, n, 1, device=device)
    support = extrema(images)
    base = images.new_tensor(cams)
    size = 4096
    elev = torch.multinomial(pitch[0].softmax(-1), size, True, generator=rng).T.float() * 5 - 50
    az = torch.multinomial(rel[0, 0].softmax(-1), size, True, generator=rng).T.float() * 10 + 139
    az[size // 2 :] = torch.rand((size // 2, n), device=device, generator=rng) * 360
    angles = torch.stack([az, elev], -1)
    angles[0] = base
    angles[:, 0, 0] = 139
    scores = (support, i, j, pitch[0].log_softmax(-1), rel[0].log_softmax(-1))
    for step in [20, 12, 8, 5, 3, 1.5]:
        loss = pair_scores(angles, *scores)
        elite = angles[loss.topk(256, largest=False).indices]
        angles = elite.repeat(16, 1, 1)
        noise = torch.randn(angles.shape, device=device, generator=rng) * step
        noise[:, :, 1] *= 0.55
        angles[256:] += noise[256:]
        angles[:, 0, 0] = 139
        angles[:, :, 1].clamp_(-50, 70)
    loss = pair_scores(angles, *scores)
    # Keep diverse solutions before the more expensive multi-ray test.
    selected = []
    indices = []
    for _ in range(48):
        best = loss.argmin()
        indices.append(best)
        selected.append(angles[best])
        gap = angles - angles[best]
        gap[:, :, 0] = (gap[:, :, 0] + 180) % 360 - 180
        loss = loss + 1.5 * (gap.square().mean((1, 2)) < 64)
    top = torch.cat([base[None], torch.stack(selected)])
    data = pixels(images, rng)
    chunks = max(1, 128 // n)
    error = torch.cat([consistency(chunk, data) for chunk in top.split(chunks)])
    objective = error + 0.065 * pair_scores(top, *scores)
    chosen = top[objective.argmin()].clone()
    chosen[:, 0] %= 360
    return ids, chosen.tolist()
