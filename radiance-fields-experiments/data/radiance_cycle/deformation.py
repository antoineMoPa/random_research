"""Draw one mild 3D warp per source image and render all its targets from that field."""
import math
from typing import NamedTuple

import torch
from torch.nn.functional import grid_sample, interpolate

from .backgrounds import training_images
from .core import BACKGROUND, FACES, ISO, render_field
from .image_pose import draw_poses, translate

FAMILIES = ('scale', 'sine_scale', 'offset', 'linear', 'box', 'lattice')
RECIPE = dict(version=1, seed=48126, evaluation_seed=48127, families=list(FAMILIES),
              scale=0.055, wave_amplitude=0.065, wave_periods=[0.65, 1.0, 1.55],
              offset=0.06, linear=0.045, box=0.075, lattice=0.045, lattice_side=3,
              teacher_render_side=48, teacher_ray_steps=32)


class Deformation(NamedTuple):
    matrix: torch.Tensor
    offset: torch.Tensor
    wave: torch.Tensor
    box: torch.Tensor
    lattice: torch.Tensor


def draw_deformations(count, generator, device, families=None):
    def symmetric(*shape):
        return torch.rand((count, *shape), generator=generator, device=device) * 2 - 1

    if families is None:
        families = torch.randint(len(FAMILIES), (count,), generator=generator, device=device)
    scale, sine, offset, linear, box, lattice = [(families == i) for i in range(len(FAMILIES))]
    matrix = torch.eye(3, device=device) * (1 + symmetric(1, 1) * RECIPE['scale'] * scale[:, None, None])
    matrix = matrix + symmetric(3, 3) * RECIPE['linear'] * linear[:, None, None]
    translation = symmetric(3) * RECIPE['offset'] * offset[:, None]
    period_indices = torch.randint(len(RECIPE['wave_periods']), (count,), generator=generator, device=device)
    periods = matrix.new_tensor(RECIPE['wave_periods'])[period_indices]
    wave = torch.stack((symmetric() * RECIPE['wave_amplitude'] * sine,
                        2 * math.pi / periods, symmetric() * math.pi), dim=-1)
    box_amount = symmetric(2) * RECIPE['box'] * box[:, None]
    side = RECIPE['lattice_side']
    lattice_offsets = symmetric(3, side, side, side) * RECIPE['lattice'] * lattice[:, None, None, None, None]
    return Deformation(matrix, translation, wave, box_amount, lattice_offsets)


def inverse_points(points, deformation):
    """Map points in the deformed frame into the original frame."""
    matrix, offset, wave, box, lattice = deformation
    height = points[..., 1]
    amplitude, frequency, phase = wave[:, None].unbind(dim=-1)
    periodic = amplitude * torch.sin(height * frequency + phase)
    taper = height[..., None].clamp(-1, 1) * box[:, None]
    stretch = periodic[..., None] + taper
    scaling = torch.cat((stretch[..., :1], torch.zeros_like(stretch[..., :1]), stretch[..., 1:]), dim=-1)
    grid = points.flip(-1).reshape(len(points), -1, 1, 1, 3)
    local = grid_sample(lattice, grid, padding_mode='border', align_corners=True)
    local = local[:, :, :, 0, 0].transpose(1, 2)
    return torch.bmm(points, matrix.transpose(1, 2)) + offset[:, None] + points * scaling + local


def forward_points(points, deformation):
    """Invert the small backward warp for mesh-based evaluation references."""
    result = points.clone()
    for _ in range(12):
        result = result + points - inverse_points(result, deformation)
    return result


def warp_fields(fields, rotations, deformation, xyz):
    """Apply the sampled pose and deformation together in one trilinear resampling."""
    points = inverse_points(xyz.expand(len(fields), -1, -1), deformation)
    grid = torch.bmm(points, rotations.transpose(1, 2)).flip(-1).reshape(*fields.shape[:-1], 3)
    alpha = fields[..., 3:]
    packed = torch.cat((fields[..., :3] * alpha, alpha), dim=-1).permute(0, 4, 1, 2, 3)
    sampled = grid_sample(packed, grid, align_corners=True).permute(0, 2, 3, 4, 1)
    opacity = sampled[..., 3:]
    return torch.cat((sampled[..., :3] / opacity.clamp_min(1e-8), opacity), dim=-1)


def coordinate_grid(fields):
    axis = torch.linspace(-1, 1, fields.shape[1], device=fields.device, dtype=fields.dtype)
    return torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), dim=-1).reshape(1, -1, 3)


def teacher_rgba(fields, camera, side):
    rendered_side = min(side, RECIPE['teacher_render_side'])
    rgb, opacity = render_field(fields, *camera, side=rendered_side, steps=RECIPE['teacher_ray_steps'],
                                return_alpha=True)
    alpha = opacity[..., None].clamp(0, 1)
    premultiplied = (rgb - (1 - alpha) * rgb.new_tensor(BACKGROUND)).clamp(0, 1)
    rgba = torch.cat((premultiplied, alpha), dim=-1)
    if rendered_side != side:
        rgba = interpolate(rgba.permute(0, 3, 1, 2), size=(side, side), mode='bilinear',
                           align_corners=False).permute(0, 2, 3, 1)
    return rgba


def on_background(rgba):
    return rgba[..., :3] + (1 - rgba[..., 3:]) * rgba.new_tensor(BACKGROUND)


@torch.no_grad()
def deformation_targets(data, step, xyz):
    fields = data['field']
    transforms = data['deformation_pose_transforms']
    device = fields.device
    generator = torch.Generator(device=device).manual_seed(RECIPE['seed'] + step)
    deformation = draw_deformations(len(fields), generator, device)
    indices, shifts = draw_poses(len(fields), transforms.shape[1] - 1, device, step,
                                canonical_probability=0, max_shift_fraction=data['pose_shift_fraction'])
    rows = torch.arange(len(fields), device=device)
    rotations = transforms[rows, indices]
    side = data['image'].shape[1]
    warped = torch.empty_like(fields)
    for block in rows.split(8):
        part = Deformation(*(value[block] for value in deformation))
        warped[block] = warp_fields(fields[block], rotations[block], part, xyz)
    iso = teacher_rgba(warped, ISO, side)
    views = [on_background(teacher_rgba(warped, camera[1:], side)) for camera in FACES]
    atlas = torch.cat((torch.cat(views[:3], dim=2), torch.cat(views[3:], dim=2)), dim=1)
    shifted = translate(iso, shifts)
    source = training_images(on_background(shifted), 1 - shifted[..., 3:], step)
    return source, (atlas, warped, on_background(iso))
