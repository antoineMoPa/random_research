"""Supervise image-conditioned fields by rendering random training cameras."""
import math

import torch
from torch.nn.functional import grid_sample

from .core import ray_samples


RECIPE = dict(seed=78026, objects_per_step=4, render_side=32, ray_steps=64,
              pitch_limit=55, loss_weight=0.02, target='projected_clean_voxel_field')


def camera_draws(count, seed, pitch_limit):
    generator = torch.Generator().manual_seed(seed)
    draws = torch.rand(count, 2, generator=generator)
    yaw = draws[:, 0] * 360
    pitch = torch.rad2deg(((2 * draws[:, 1] - 1) * math.sin(math.radians(pitch_limit))).asin())
    return list(zip(yaw.tolist(), pitch.tolist()))


def opacity_renderer(fields, yaw, pitch, side, steps):
    """Integrate opacity using the same rays and voxel spacing as the RGB renderer."""
    xyz, length_per_step = ray_samples(yaw, pitch, side, steps, fields.device)
    grid = xyz[..., [2, 1, 0]].reshape(1, side, side, steps, 3).expand(len(fields), -1, -1, -1, -1)
    alpha = grid_sample(fields[..., 3].unsqueeze(1), grid, align_corners=True)[:, 0]
    inverse_spacing = (fields.shape[1] - 1) / 2
    extinction = -torch.log1p(-alpha.clamp(0, 1 - 1e-6)) * inverse_spacing
    optical_depth = extinction.sum(-1) * length_per_step.reshape(side, side)
    return -optical_depth.neg().expm1()


def mask_loss(prediction, target):
    difference = prediction - target
    background = 1 - target
    excess = (difference.relu() * background).sum((-2, -1)) / background.sum((-2, -1)).clamp_min(1)
    missing = ((-difference).relu() * target).sum((-2, -1)) / target.sum((-2, -1)).clamp_min(1)
    return (excess + missing).mean()


def sampled_silhouette_loss(model, source, clean_field, step, recipe):
    seed = recipe['seed'] + step
    generator = torch.Generator(device=source.device).manual_seed(seed)
    rows = torch.randperm(len(source), device=source.device, generator=generator)[:recipe['objects_per_step']]
    fields = model.infer_field(source[rows])
    reference = clean_field[rows]
    losses = []
    for yaw, pitch in camera_draws(recipe['cameras'], seed, recipe['pitch_limit']):
        camera = (yaw, pitch, recipe['render_side'], recipe['ray_steps'])
        with torch.no_grad():
            target = opacity_renderer(reference, *camera)
        losses.append(mask_loss(opacity_renderer(fields, *camera), target))
    return torch.stack(losses).mean()
