"""Estimate voxel colors by backprojecting visible residuals from the submitted photos only."""

import torch
import torch.nn.functional as F
from .scenes import BG, RIG
from radiance_cycle.core import ray_samples


@torch.inference_mode(False)
def residual_update(field, inputs, cams, steps=144, side=192):
    # Local Jacobian-vector product for RGB with fixed opacity. The extra channel
    # of ones supplies accumulated per-voxel visibility for normalization.
    a = field.detach().clone()[..., 3]
    colors = torch.cat([field[..., :3].detach().clone(), torch.ones_like(a[..., None])], -1)
    colors.requires_grad_(True)
    observed = F.interpolate(inputs.clone().movedim(-1, 1), size=(side, side), mode="area")
    bg = a.new_tensor(BG)[None, :, None, None]
    total = torch.zeros_like(colors)
    for i, (yaw, pitch) in enumerate(cams):
        xyz, spacing = ray_samples(yaw, pitch, side, steps, a.device)
        grid = xyz.flip(-1).view(1, side, side, steps, 3)
        del xyz
        density = F.grid_sample(a[:, None], grid, align_corners=True)
        scaled = spacing.view(1, 1, side, side, 1) * 63.5
        alpha = 1 - (1 - density.clamp(0, 1 - 1.0e-6)).pow(scaled)
        trans = F.pad((1 - alpha).cumprod(-1), (1, 0), value=1.0)
        weights = trans[..., :-1] * alpha / density.clamp_min(1.0e-6)
        with torch.enable_grad():
            samples = F.grid_sample((colors * a[..., None]).movedim(-1, 1), grid, align_corners=True)
            image = (samples * weights).sum(-1)
            error = observed[i : i + 1] - image[:, :3].detach() - bg * trans[..., -1]
            foreground = (observed[i : i + 1] - bg).abs().amax(1, keepdim=True) > 0.025
            reliable = foreground * (1 - trans[..., -1]).square()
            robust = error.clamp(-0.19, 0.19)
            delta = torch.cat([robust, torch.ones_like(error[:, :1])], 1) * reliable
            total += torch.autograd.grad(image, colors, grad_outputs=delta)[0]
        del density, alpha, grid, weights, trans, samples, image
    return total


def reproject(field, rgb, cams, amount=0.8):
    update = residual_update(field, rgb, cams)
    step = update[..., :3] / (update[..., 3:] + 0.12)
    # Irregular poses are less reliable, so limit texture corrections there.
    if len(cams) > 1 and tuple(map(tuple, cams)) != RIG:
        amount *= 0.55
    return torch.cat([(field[..., :3] + amount * step).clamp(0, 1), field[..., 3:]], -1)
