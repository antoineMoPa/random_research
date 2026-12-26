"""Constrained inverse rendering of source pixels. No reference cameras or unseen images."""

import torch
import torch.nn.functional as F
from .scenes import BG, RIG, basis


def rays(images, cams, gen, count=12288):
    n, h, w = images.shape[:3]
    rgb = images[..., :3]
    fg = ((rgb - rgb.new_tensor(BG)).abs().amax(-1) * 24).clamp(0, 1)
    # Include boundaries on both sides. Dark foreground can match the background,
    # so missing foreground observations alone should never erase a surface.
    padded = F.max_pool2d(fg[:, None], 11, 1, 5)[:, 0]
    importance = (0.035 + padded).flatten()
    cdf = importance.cumsum(0)
    rot = basis(rgb.new_tensor(cams))
    z = (torch.arange(176, device=rgb.device) + 0.5) * (2.8 / 176) - 1.4
    while True:
        rnd = torch.rand(count, device=rgb.device, generator=gen)
        idx = torch.searchsorted(cdf, rnd * cdf[-1]).clamp_max(len(cdf) - 1)
        camera = rot[idx // (h * w)]
        coord = (torch.stack([idx % w, idx // w % h], -1) + 0.5) * (2.16 / w) - 1.08
        origin = (coord[:, :, None] * camera[:, :2]).sum(1)
        grid = origin[:, None] + camera[:, None, 2] * z[:, None]
        yield grid.flip(-1).view(1, count, 1, len(z), 3), rgb.reshape(-1, 3)[idx], fg.flatten()[idx]


def render(field, grid):
    premul = torch.cat([field[..., :3] * field[..., 3:], field[..., 3:]], -1)
    values = F.grid_sample(premul.movedim(-1, 1), grid, align_corners=True)[0, :, :, 0]
    mask = values[3].clamp(0, 1 - 1e-6)
    trans = (1 - mask).cumprod(-1)
    image = (values[:3] * F.pad(trans[:, :-1], (1, 0), value=1)).sum(-1).T
    return image + trans[:, -1:] * image.new_tensor(BG), 1 - trans[:, -1]


@torch.inference_mode(False)
def fit(field, rgb, cams, steps=28, color_only=False, smooth=False):
    prior = field.detach().clone()
    a = prior[..., 3:]
    logits = torch.logit(a.clamp(1e-7, 1 - 1e-7))
    # Irregular collections have larger camera uncertainty.
    confident = tuple(map(tuple, cams)) == RIG or len(cams) == 1
    scale = 1.0 if confident else 0.55
    gen = torch.Generator(device=field.device).manual_seed(338)
    samples = rays(rgb.clone(), cams, gen)
    color = torch.zeros_like(prior[..., :3], requires_grad=True)
    density = torch.zeros_like(a, requires_grad=not color_only)
    opt = torch.optim.Adam(
        [dict(params=[color], lr=0.055 * scale), dict(params=[density], lr=0.18 * scale)], eps=1.0e-7
    )

    def decode():
        opacity = a if color_only else (logits + density).sigmoid()
        return torch.cat([(prior[..., :3] + color).clamp(0, 1), opacity], -1)

    with torch.enable_grad():
        for i in range(steps):
            if i in (steps // 2, steps * 4 // 5):
                for group in opt.param_groups:
                    group["lr"] *= 0.45
            opt.zero_grad(set_to_none=True)
            grid, target, mask = next(samples)
            pred, alpha = render(decode(), grid)
            error = ((pred - target).square() + 0.0009).sqrt().mean(1)
            loss = (error + 0.24 * (alpha - mask).abs()).mean()
            reg = (
                a * (color.square().mean(-1, keepdim=True) + 0.012 * density.square())
            ).sum() / a.sum().clamp_min(1)
            (loss + 0.36 * reg).backward()
            opt.step()
    with torch.no_grad():
        if smooth:
            # Adjacent cells should share corrections. Suppress isolated changes
            # behind the visible surface where the rendering gradient is weak.
            confidence = a / (a + 0.08)

            def pool(x):
                return F.avg_pool3d(x.movedim(-1, 1), 3, 1, 1).movedim(1, -1)

            mean = pool(color * confidence) / pool(confidence).clamp_min(0.1)
            gain = 0.76 if len(cams) > 1 else 0.35
            delta = gain * (0.6 * confidence * color + 0.4 * mean)
            alpha = a if color_only else (logits + 0.45 * density).sigmoid()
            return torch.cat([(prior[..., :3] + delta).clamp(0, 1), alpha], -1)
        return decode()
