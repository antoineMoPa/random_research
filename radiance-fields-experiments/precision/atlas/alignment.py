"""Refine relative camera angles by fitting the visual hull to foreground rays."""

import torch
import torch.nn.functional as F
from .register import foreground, register
from .scenes import RIG, basis


def observations(images, count=320):
    # Each foreground pixel should admit a depth that is inside all silhouettes.
    # Sample boundary rays more frequently, but retain textured interiors.
    size = 128
    rgb, mask = foreground(images, size)
    m = mask[:, None].float()
    interior = -F.max_pool2d(-m, 5, 1, 2)
    weights = (m * 1.2 - interior).flatten(1)
    rng = torch.Generator(device=images.device).manual_seed(9173)
    cdf = weights.cumsum(1)
    samples = (
        torch.arange(count, device=images.device)[None]
        + torch.rand((len(m), count), device=images.device, generator=rng)
    ) / count
    ids = torch.searchsorted(cdf, samples * cdf[:, -1:]).clamp_max(size * size - 1)
    xy = (torch.stack([ids % size, ids // size], -1).float() + 0.5) * (2.16 / size) - 1.08
    colors = rgb.flatten(2).transpose(1, 2)[torch.arange(len(m), device=m.device)[:, None], ids]
    # Smooth multi-scale approximation to the exterior distance.
    support = (
        0.5 * m
        + 0.25 * F.avg_pool2d(m, 5, 1, 2)
        + 0.15 * F.avg_pool2d(m, 13, 1, 6)
        + 0.10 * F.avg_pool2d(m, 27, 1, 13)
    )
    filtered = F.avg_pool2d(rgb * m, 3, 1, 1) / F.avg_pool2d(m, 3, 1, 1).clamp_min(0.01)
    return xy, colors, torch.cat([support, filtered], 1)


def energy(angles, xy, colors, maps, steps, frame=None):
    n = len(xy)
    r = basis(angles)
    z = torch.linspace(-1, 1, steps, device=r.device)
    if frame is not None:
        shift = frame[:, None, :2]
        scale = frame[:, None, 2:]
        xy = (xy - shift * 1.08) / scale
    points = (xy @ r[:, :2])[:, :, None] + r[:, None, None, 2] * z[None, None, :, None]
    projected = points.reshape(1, -1, 3) @ r[:, :2].transpose(1, 2) / 1.08
    if frame is not None:
        projected = projected * scale + shift
    grid = projected.view(n, n, -1, 2)
    values = F.grid_sample(maps, grid, align_corners=False).reshape(n, 4, n, len(xy[0]), steps)
    support = values[:, 0]
    error = values[:, 1:] - colors.permute(2, 0, 1)[None, ..., None]
    # Occluded colors are outliers. Constrain the fit most strongly at silhouettes.
    error = (error.square().sum(1) + 0.001).sqrt().clamp_max(0.40)
    per_image = 1 - support + 0.4 * error
    cost = per_image.mean(0) + 0.3 * per_image.amax(0)
    return (-0.012 * torch.logsumexp(-cost / 0.012, -1)).mean()


@torch.inference_mode(False)
def polish(images, cams, reframe=False):
    original = images.new_tensor(cams)
    with torch.no_grad():
        obs = observations(images.clone())
    angles = original.clone().requires_grad_()
    offset = torch.zeros((len(angles), 3), device=angles.device, requires_grad=reframe)
    canonical = angles.new_tensor([0.0, 0.0, 1.0])

    def frame():
        return canonical + offset * angles.new_tensor([0.009, 0.009, 0.014])

    fixed = tuple(map(tuple, cams)) == RIG
    opt = torch.optim.Adam([angles, offset], lr=1.1)
    with torch.enable_grad():
        for i in range(28):
            if i in (12, 21):
                opt.param_groups[0]["lr"] *= 0.4
            opt.zero_grad(set_to_none=True)
            loss = energy(original if fixed else angles, *obs, steps=80, frame=frame() if reframe else None)
            drift = ((angles - original).square() * angles.new_tensor([0.000046, 0.00012])).mean()
            (loss + drift + 0.00019 * offset.square().mean()).backward()
            opt.step()
    with torch.no_grad():
        angles[:, 0] = (angles[:, 0] - angles[0, 0] + original[0, 0]) % 360
        angles[:, 1].clamp_(-60, 75)
    if reframe:
        from .framing import warp

        with torch.no_grad():
            return angles.tolist(), warp(images.clone(), frame())
    return angles.tolist()


def aligned(net, images):
    ids, cams = register(net, images)
    if len(ids) < 2 or tuple(map(tuple, cams)) == RIG:
        return ids, cams
    return ids, polish(images[ids], cams)


def refine_collection(net, images, cropped):
    if not cropped:
        ids, cams = aligned(net, images)
        return ids, cams, images[ids]
    from .pose import Ensemble

    ids, cams = register(net.net if isinstance(net, Ensemble) else net, images)
    if len(ids) < 2:
        return ids, cams, images[ids]
    corrected, selected = polish(images[ids], cams, True)
    return ids, corrected, selected
