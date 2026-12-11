"""Small direct image-to-radiance-field baseline with fixed held-out objects."""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'radiance-fields-experiments/data'))
from radiance_cycle.backgrounds import PATTERNED_RECIPE, backdrop, source_objects
from radiance_cycle.core import BACKGROUND, ISO, field_loss, ray_samples, render_field
from radiance_cycle.image_pose import rotate_fields, translate
from radiance_cycle.mesh import camera, camera_basis, load_object, render_mesh
from radiance_cycle.pose_evaluation import UNSEEN, NOVEL, tomato
from radiance_cycle.silhouette import camera_draws, mask_loss, opacity_renderer
from radiance_cycle.source_degradation import RECIPE as SOURCE_DEGRADATION_RECIPE, degrade_sources

MODEL_BYTES = 92_000_000
LARGE_MODEL_BYTES = 100_000_000
DEFAULT_SOURCE_DEGRADATION_PROBABILITY = .35
MONOCHROME_GRAY = .75
MAX_FIELD_SIDE = 64
MONOCHROME_BACKGROUND = float(np.mean(BACKGROUND))
SOURCE_DATASET = 'radiance-fields-experiments/data/94/runs/width164/dataset.pt'
COMPARISON_TILE = 128
COMPARISON_ROW = 150
COMPARISON_HEADER = 60

class SpatialRefinement(nn.Module):
    """Condition voxel logits on the image patches projected onto the field."""

    def __init__(self, width, side=16, use_pixels=False, use_mask=False, mask_support=False,
                 project_source_color=False, foreground_opacity=False):
        super().__init__()
        if use_mask and not use_pixels:
            raise ValueError('Foreground mask features require local pixels')
        if (mask_support or project_source_color or foreground_opacity) and not use_mask:
            raise ValueError('Foreground-conditioned refinement requires a learned mask')
        self.reduce = nn.Conv2d(32, 8 - 4 * use_pixels - use_mask, 1)
        self.use_pixels = use_pixels
        self.mask_head = None
        if use_mask:
            self.mask_head = nn.Sequential(nn.Conv2d(4, 8, 3, padding=1), nn.GELU(), nn.Conv2d(8, 1, 1))
        self.support_gain = nn.Parameter(torch.zeros(())) if mask_support else None
        self.source_color_gain = nn.Parameter(torch.zeros(())) if project_source_color else None
        self.foreground_gain = nn.Parameter(torch.zeros(())) if foreground_opacity else None
        self.refine = nn.Sequential(
            nn.Conv3d(12, width, 3, padding=1), nn.GELU(),
            nn.Conv3d(width, 4, 3, padding=1),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)
        self.side = side
        axis = torch.linspace(-1, 1, side)
        xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), dim=-1)
        right, up, forward = camera(*ISO)
        grid = xyz @ torch.tensor(np.stack((right, up), axis=-1), dtype=axis.dtype) / 1.08
        self.register_buffer('grid', grid.reshape(1, side * side, side, 2), persistent=False)
        if project_source_color or foreground_opacity:
            depth = xyz @ torch.tensor(forward, dtype=axis.dtype)
        if project_source_color:
            front_weight = (1 - depth).clamp(0, 2) / 2
            self.register_buffer('front_weight', front_weight, persistent=False)
        if foreground_opacity:
            depth_weight = torch.exp(-.5 * (depth / .38).square())
            self.register_buffer('depth_weight', depth_weight, persistent=False)

    def forward(self, logits, patches, pixels=None, *, return_mask=False):
        if return_mask and self.mask_head is None:
            raise ValueError('This refinement block has no foreground mask head')
        grid = self.grid.expand(len(patches), -1, -1, -1)
        features = F.grid_sample(self.reduce(patches), grid, align_corners=False)
        if self.use_pixels:
            if self.mask_head is not None:
                mask_logits = self.mask_head(pixels)
                pixels = torch.cat((pixels, mask_logits.sigmoid()), dim=1)
            local = F.grid_sample(pixels, grid, align_corners=False)
            features = torch.cat((features, local), dim=1)
        features = features.reshape(len(patches), 8, self.side, self.side, self.side)
        refined = logits + self.refine(torch.cat((logits, features), dim=1))
        if self.support_gain is not None or self.source_color_gain is not None or self.foreground_gain is not None:
            projected = local.reshape(len(patches), 5, self.side, self.side, self.side)
            mask_probability = projected[:, -1:]
        if self.support_gain is not None:
            reduction = self.support_gain.clamp(0, 4) * (1 - mask_probability)
            refined = torch.cat((refined[:, :3], refined[:, 3:] - reduction), dim=1)
        if self.foreground_gain is not None:
            foreground = 2 * (mask_probability - .5).relu()
            addition = self.foreground_gain.clamp(0, 4) * self.depth_weight * foreground
            refined = torch.cat((refined[:, :3], refined[:, 3:] + addition), dim=1)
        if self.source_color_gain is not None:
            blend = self.source_color_gain.clamp(0, 1) * self.front_weight * mask_probability
            colors = torch.lerp(refined[:, :3], projected[:, :3].logit(eps=.02), blend)
            refined = torch.cat((colors, refined[:, 3:]), dim=1)
        return (refined, mask_logits) if return_mask else refined

def resize_rgb(images, side):
    if images.shape[-3:-1] == (side, side):
        return images
    channels = images.reshape(-1, *images.shape[-3:]).permute(0, 3, 1, 2)
    resized = F.interpolate(channels, size=(side, side), mode='area')
    return resized.permute(0, 2, 3, 1).reshape(*images.shape[:-3], side, side, images.shape[-1])

def local_image_features(image):
    image = image.permute(0, 3, 1, 2)
    edges = torch.cat((image[:, :, 0], image[:, :, -1], image[..., 0], image[..., -1]), dim=-1)
    border_color = edges.median(dim=-1).values[..., None, None]
    contrast = (image - border_color).abs().amax(dim=1, keepdim=True)
    return torch.cat((image, contrast), dim=1)

def refine_grid_logits(logits, side, *, interpolate_opacity=False):
    """Raise grid resolution while keeping opacity tied to voxel spacing."""
    spacing_ratio = (logits.shape[-1] - 1) / (side - 1)
    colors = F.interpolate(logits[:, :3], size=side, mode='trilinear', align_corners=True)
    if interpolate_opacity:
        opacity = F.interpolate(logits[:, 3:].sigmoid(), size=side, mode='trilinear', align_corners=True)
        optical_depth = -torch.log1p(-opacity.clamp(max=1 - 1e-6))
    else:
        optical_depth = F.softplus(logits[:, 3:])
        optical_depth = F.interpolate(optical_depth, size=side, mode='trilinear', align_corners=True)
    optical_depth = optical_depth * spacing_ratio
    opacity_logit = (-torch.expm1(-optical_depth)).clamp_min(1e-8).log() + optical_depth
    return torch.cat((colors, opacity_logit), dim=1)

class FieldPatchAttention(nn.Module):
    """Decode a small grid of queries that attend to individual source patches."""

    def __init__(self, width):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(64, width) * .02)
        self.attend = nn.MultiheadAttention(width, 4, kdim=32, vdim=32, batch_first=True)
        self.decode = nn.Sequential(nn.Conv3d(width, width, 1), nn.GELU(), nn.Conv3d(width, 4, 3, padding=1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, tokens, side):
        queries = self.queries.unsqueeze(0).expand(len(tokens), -1, -1)
        values, _ = self.attend(queries, tokens, tokens, need_weights=False)
        voxels = values.transpose(1, 2).reshape(len(tokens), -1, 4, 4, 4)
        return F.interpolate(self.decode(voxels), size=side, mode='trilinear', align_corners=True)

class LargeOpacityRefinement(nn.Module):
    """Predict a 32³ opacity correction from a native 128-pixel image."""
    input_side = 128
    side = 32

    def __init__(self):
        super().__init__()
        width = 512
        self.patch = nn.Conv2d(3, width, 8, stride=8)
        self.position = nn.Parameter(torch.randn(1, 256, width) * .02)
        layer = nn.TransformerEncoderLayer(width, 8, 1024, dropout=0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 10, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.expand = nn.Linear(width, 64 * 4 ** 3)
        self.decode = nn.Sequential(
            nn.ConvTranspose3d(64, 32, 4, 2, 1), nn.GELU(),
            nn.ConvTranspose3d(32, 16, 4, 2, 1), nn.GELU(),
            nn.ConvTranspose3d(16, 8, 4, 2, 1), nn.GELU(),
        )
        self.local = nn.Conv2d(width, 8, 1)
        self.opacity = nn.Conv3d(17, 1, 3, padding=1)
        nn.init.zeros_(self.opacity.weight)
        nn.init.zeros_(self.opacity.bias)
        axis = torch.linspace(-1, 1, self.side)
        xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), dim=-1)
        right, up, _ = camera(*ISO)
        grid = xyz @ torch.tensor(np.stack((right, up), axis=-1), dtype=axis.dtype) / 1.08
        self.register_buffer('grid', grid.reshape(1, self.side ** 2, self.side, 2), persistent=False)

    def forward(self, logits, image):
        if logits.shape[-1] != self.side:
            logits = refine_grid_logits(logits, self.side, interpolate_opacity=True)
        image = resize_rgb(image, self.input_side)
        tokens = self.encoder(self.patch(image.permute(0, 3, 1, 2)).flatten(2).transpose(1, 2) + self.position)
        volume = self.decode(self.expand(tokens.mean(1)).reshape(-1, 64, 4, 4, 4))
        patches = self.local(tokens.transpose(1, 2).reshape(len(image), -1, 16, 16))
        local = F.grid_sample(patches, self.grid.expand(len(image), -1, -1, -1), align_corners=False)
        local = local.reshape(len(image), 8, self.side, self.side, self.side)
        delta = self.opacity(torch.cat((volume, local, logits[:, 3:]), dim=1))
        return torch.cat((logits[:, :3], logits[:, 3:] + delta), dim=1)


class ImageToField(nn.Module):
    def __init__(self, adapter=0, refinement_widths=(), field_side=16, fine_widths=(), pixel_widths=(),
                 mask_blocks=(), attention_widths=(), output_blocks=(), support_blocks=(), color_blocks=(),
                 foreground_blocks=(), monochrome=False, large_refinement=False):
        super().__init__()
        self.monochrome = monochrome
        self.patch = nn.Conv2d(3, 32, 4, stride=4)
        self.position = nn.Parameter(torch.randn(1, 256, 32) * .02)
        layer = nn.TransformerEncoderLayer(32, 4, 64, batch_first=True, dropout=0, norm_first=True)
        self.attention = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.adapter = nn.Sequential(nn.Linear(32, adapter), nn.GELU(), nn.Linear(adapter, 32)) if adapter else None
        self.expand = nn.Linear(32, 16 * 4 * 4 * 4)
        self.decode = nn.Sequential(nn.ConvTranspose3d(16, 16, 4, 2, 1), nn.GELU(),
                                    nn.ConvTranspose3d(16, 8, 4, 2, 1), nn.GELU(),
                                    nn.Conv3d(8, 4, 3, padding=1))
        self.refinements = nn.ModuleList(SpatialRefinement(width) for width in refinement_widths)
        self.field_side = field_side
        self.fine_refinements = nn.ModuleList(SpatialRefinement(width, field_side) for width in fine_widths)
        self.pixel_refinements = nn.ModuleList(
            SpatialRefinement(width, field_side, use_pixels=True, use_mask=index in mask_blocks,
                              mask_support=index in support_blocks, project_source_color=index in color_blocks,
                              foreground_opacity=index in foreground_blocks)
            for index, width in enumerate(pixel_widths)
        )
        self.field_attention = nn.ModuleList(FieldPatchAttention(width) for width in attention_widths)
        self.output_image_sides = tuple(block[2] if len(block) >= 3 else 64 for block in output_blocks)
        self.output_opacity_resampling = tuple(len(block) == 4 and block[3] for block in output_blocks)
        self.large_refinement = LargeOpacityRefinement() if large_refinement else None
        self.input_side = max((LargeOpacityRefinement.input_side if large_refinement else 64,
                               *self.output_image_sides))
        self.output_side = (output_blocks[-1][1] if output_blocks else
                            LargeOpacityRefinement.side if large_refinement else field_side)
        self.output_refinements = nn.ModuleList(
            SpatialRefinement(block[0], block[1], use_pixels=True) for block in output_blocks
        )

    def refine_output(self, logits, patches, pixels):
        for refinement, image_side, interpolate_opacity in zip(
            self.output_refinements, self.output_image_sides, self.output_opacity_resampling,
        ):
            if logits.shape[-1] != refinement.side:
                logits = refine_grid_logits(logits, refinement.side, interpolate_opacity=interpolate_opacity)
            logits = refinement(logits, patches, pixels[image_side])
        return logits

    def decode_field(self, logits):
        if self.monochrome:
            opacity = logits[:, 3:].sigmoid()
            gray = torch.full_like(logits[:, :3], MONOCHROME_GRAY)
            return torch.cat((gray, opacity), dim=1).permute(0, 2, 3, 4, 1)
        return logits.sigmoid().permute(0, 2, 3, 4, 1)

    def forward(self, image, *, return_parent=False, return_mask=False):
        if return_parent and not self.pixel_refinements:
            raise ValueError('Returning the parent output requires a pixel refinement block')
        if return_mask and (not self.pixel_refinements or self.pixel_refinements[-1].mask_head is None):
            raise ValueError('Returning a mask requires a mask head in the final pixel block')
        encoder_image = resize_rgb(image, 64)
        tokens = self.patch(encoder_image.permute(0, 3, 1, 2)).flatten(2).transpose(1, 2) + self.position
        tokens = self.attention(tokens)
        if self.adapter is not None:
            tokens = tokens + self.adapter(tokens)
        value = self.expand(tokens.mean(1)).reshape(-1, 16, 4, 4, 4)
        logits = self.decode(value)
        if self.refinements or self.fine_refinements or self.pixel_refinements or self.output_refinements:
            patches = tokens.transpose(1, 2).reshape(-1, 32, 16, 16)
            for refinement in self.refinements:
                logits = refinement(logits, patches)
        if self.field_side != 16:
            logits = refine_grid_logits(logits, self.field_side)
            for refinement in self.fine_refinements:
                logits = refinement(logits, patches)
        if self.pixel_refinements or 64 in self.output_image_sides:
            pixels = local_image_features(encoder_image)
        if self.pixel_refinements:
            for index, refinement in enumerate(self.pixel_refinements):
                is_last = index == len(self.pixel_refinements) - 1
                if return_parent and is_last:
                    parent_logits = logits.detach()
                if return_mask and is_last:
                    logits, mask_logits = refinement(logits, patches, pixels, return_mask=True)
                else:
                    logits = refinement(logits, patches, pixels)
        for attention in self.field_attention:
            residual = attention(tokens, self.field_side)
            logits = logits + residual
            if return_parent:
                parent_logits = parent_logits + residual.detach()
        if self.large_refinement is not None:
            logits = self.large_refinement(logits, image)
            if return_parent:
                with torch.no_grad():
                    parent_logits = self.large_refinement(parent_logits, image)
        if self.output_refinements:
            output_pixels = {
                side: pixels if side == 64 else local_image_features(resize_rgb(image, side))
                for side in dict.fromkeys(self.output_image_sides)
            }
            logits = self.refine_output(logits, patches, output_pixels)
            if return_parent:
                with torch.no_grad():
                    parent_logits = self.refine_output(parent_logits, patches, output_pixels)
        field = self.decode_field(logits)
        if return_parent:
            parent_field = self.decode_field(parent_logits)
        if return_mask:
            return (field, parent_field, mask_logits) if return_parent else (field, mask_logits)
        return (field, parent_field) if return_parent else field

def widen_pixel_state(parent_state, model, index, old_width):
    """Embed the inherited convolutions and initialize new output channels to zero contribution."""
    prefix = f'pixel_refinements.{index}.refine.'
    inherited = parent_state.copy()
    initialized = model.state_dict()
    for suffix in ('0.weight', '0.bias'):
        key = prefix + suffix
        expanded = initialized[key].clone()
        expanded[:old_width].copy_(parent_state[key])
        inherited[key] = expanded
    key = prefix + '2.weight'
    expanded = torch.zeros_like(initialized[key])
    expanded[:, :old_width].copy_(parent_state[key])
    inherited[key] = expanded
    return inherited

def training_object_name(spec):
    return spec.get('source_object', spec['name']).lower().replace(' ', '-')

def distinct_training_rows(specs):
    seen = set()
    for index, spec in enumerate(specs):
        name = training_object_name(spec)
        if name in seen or name in UNSEEN or 'tomato' in name:
            continue
        seen.add(name)
        yield index, name

def diverse_additions(rows_by_name, parent_names, count, views):
    names = list(rows_by_name)
    row_indices = list(rows_by_name.values())
    masks = foreground_mask(views[row_indices]).squeeze(-1).float()
    signatures = F.adaptive_avg_pool2d(masks, (8, 8)).flatten(1)
    distances = torch.cdist(signatures, signatures)
    by_name = {name: index for index, name in enumerate(names)}
    selected = [by_name[name] for name in parent_names]
    nearest = distances[:, selected].amin(dim=1)
    nearest[selected] = -1
    additions = []
    for _ in range(count):
        index = int(nearest.argmax())
        additions.append(names[index])
        nearest = torch.minimum(nearest, distances[:, index])
        nearest[index] = -1
    return additions

def select_training_rows(specs, count, parent_names=(), new_object_offset=0, *, diversity_views=None):
    rows_by_name = {name: index for index, name in distinct_training_rows(specs)}
    retained = set(parent_names)
    remaining = [name for name in rows_by_name if name not in retained]
    additions = count - len(parent_names)
    if additions < 0 or additions + new_object_offset > len(remaining):
        raise ValueError(f'Cannot assemble {count} objects with an offset of {new_object_offset}')
    if diversity_views is not None:
        if not parent_names or new_object_offset:
            raise ValueError('Diverse additions require parent rows and no catalog offset')
        new_names = diverse_additions(rows_by_name, parent_names, additions, diversity_views)
    else:
        new_names = remaining[new_object_offset:new_object_offset + additions]
    names = [*parent_names, *new_names]
    return [(rows_by_name[name], name) for name in names]

def resize_training_field(field, side, pool=False, *, pool_opacity_fraction=1.):
    if field.shape[:3] == (side, side, side):
        return field
    field = field.permute(3, 0, 1, 2)[None]
    if pool and side < field.shape[-1]:
        opacity = field[:, 3:]
        pooled = F.adaptive_avg_pool3d(torch.cat((field[:, :3] * opacity, opacity), dim=1), side)
        coverage = pooled[:, 3:]
        color = pooled[:, :3] / coverage.clamp_min(1e-8)
        spacing_ratio = (field.shape[-1] - 1) / (side - 1)
        opacity = -torch.expm1(torch.log1p(-coverage.clamp(max=1 - 1e-6)) * spacing_ratio)
        if pool_opacity_fraction < 1:
            sampled = F.interpolate(field, size=side, mode='trilinear', align_corners=True)[:, 3:]
            opacity = sampled.lerp(opacity, pool_opacity_fraction)
        resized = torch.cat((color, opacity), dim=1)
    else:
        resized = F.interpolate(field, size=side, mode='trilinear', align_corners=True)
    return resized[0].permute(1, 2, 3, 0)

def training_color_variants(specs, ids, names):
    selected = {name: index for index, name in enumerate(names)}
    rows = list(ids)
    choices = [[index] for index in range(len(names))]
    base_rows = set(ids)
    for source_row, spec in enumerate(specs):
        index = selected.get(training_object_name(spec))
        if index is not None and source_row not in base_rows and spec.get('color_variant'):
            choices[index].append(len(rows))
            rows.append(source_row)
    slots = max(map(len, choices))
    if slots == 1:
        return rows, None
    counts = torch.tensor([len(choice) - 1 for choice in choices])
    table = torch.tensor([choice + [choice[0]] * (slots - len(choice)) for choice in choices])
    return rows, (table, counts)

def load_training(count, source, parent_names=(), new_object_offset=0, field_side=16, ray_teacher_side=0,
                  *, diverse_growth=False, pool_field_target=False, pool_opacity_fraction=1.,
                  use_color_variants=False, input_side=64):
    data = torch.load(source, map_location='cpu', mmap=True, weights_only=False)
    rows = select_training_rows(data['specs'], count, parent_names, new_object_offset,
                                diversity_views=data['heldout'] if diverse_growth else None)
    ids, names = zip(*rows)
    variants = None
    if use_color_variants:
        ids, variants = training_color_variants(data['specs'], ids, names)
    if input_side == 64:
        images = torch.stack([data['image'][i].clone() for i in ids])
        views = torch.stack([data['heldout'][i].clone() for i in ids])
    else:
        images, views = [], []
        for obj in source_objects(ROOT, data, rows=ids):
            rendered = [
                torch.from_numpy(composite(render_mesh(obj, *angles, input_side)).astype(np.float32))
                for angles in (ISO, *NOVEL)
            ]
            images.append(rendered[0])
            views.append(torch.stack(rendered[1:]))
            del obj
        images, views = torch.stack(images), torch.stack(views)
    def field_rows(side, pool=False):
        cached = data['field']
        fields = cached.new_empty((len(ids), side, side, side, cached.shape[-1]))
        for destination, index in zip(fields, ids):
            destination.copy_(
                resize_training_field(cached[index], side, pool, pool_opacity_fraction=pool_opacity_fraction)
            )
        return fields

    fields = field_rows(field_side, pool_field_target)
    ray_teacher = field_rows(ray_teacher_side) if ray_teacher_side else None
    return images, fields, views, list(names), ray_teacher, variants

def validation(input_side=64, *, target_sides=(32,)):
    folder = ROOT / 'pages/3d_games_and_rendering_research/neural-lod/jobines'
    for name in (*UNSEEN, 'synthetic-tomato'):
        obj = tomato() if name == 'synthetic-tomato' else load_object(dict(name=name, path=folder / f'{name}.glb', upright=None))
        source = render_mesh(obj, *ISO, input_side)
        targets = [np.stack([render_mesh(obj, *camera, side) for camera in NOVEL]) for side in target_sides]
        yield name, source, *targets

def composite(rgba, color=None):
    rgb = rgba[..., :3] if color is None else color
    background = np.asarray(BACKGROUND) if color is None else np.full(3, MONOCHROME_BACKGROUND)
    return rgb * rgba[..., 3:] + background * (1-rgba[..., 3:])

def augment(image, field, views, matte_probability=0., *, patterned_background_probability=0.):
    gain = .75 + torch.rand(image.shape[0], 1, 1, 3, device=image.device) * .5
    mask = foreground_mask(image)
    bg = torch.rand(image.shape[0], 1, 1, 3, device=image.device)
    if patterned_background_probability:
        draws = torch.rand(len(image), 12, device=image.device, dtype=image.dtype)
        use_pattern = draws[:, 11, None, None, None] < patterned_background_probability
        pattern = backdrop(draws, image.shape[1], recipe=PATTERNED_RECIPE)
        bg = torch.where(use_pattern, pattern, bg)
    if matte_probability:
        keep_matte = torch.rand_like(bg[:, :1, :1, :1]) < matte_probability
        bg = torch.where(keep_matte, image.new_tensor(BACKGROUND), bg)
    image = torch.where(mask, (image * gain).clamp(0, 1), bg)
    field = torch.cat(((field[..., :3] * gain[:, None]).clamp(0, 1), field[..., 3:]), -1)
    foreground = foreground_mask(views)
    views = torch.where(foreground, (views * gain).clamp(0, 1), views)
    return image, field, views, foreground

def foreground_mask(image):
    return (image - image.new_tensor(BACKGROUND)).abs().amax(-1, keepdim=True) > .02

def scale_source_inputs(image, mask, scales):
    background = image.new_tensor(BACKGROUND)
    packed = torch.cat((image - background, mask), dim=-1).permute(0, 3, 1, 2)
    transform = torch.eye(2, 3, device=image.device, dtype=image.dtype) / scales[:, None, None]
    grid = F.affine_grid(transform, packed.shape, align_corners=False)
    resized = F.grid_sample(packed, grid, align_corners=False).permute(0, 2, 3, 1)
    return resized[..., :3] + background, resized[..., 3:]

def soft_iou_loss(opacity, mask):
    intersection = (opacity * mask).sum(dim=(-2, -1))
    union = (opacity + mask).sum(dim=(-2, -1)) - intersection
    return ((union - intersection) / union.clamp_min(1)).mean()

def excess_silhouette_area(opacity, mask):
    reference_area = mask.sum(dim=(-2, -1))
    predicted_area = opacity.sum(dim=(-2, -1))
    return ((predicted_area - reference_area).relu() / reference_area.clamp_min(1)).mean()

def render_training_loss(field, views, foreground, camera_angles, silhouette_weight=0., *, soft_iou_weight=0.,
                         detach_render_opacity=False, monochrome=False, silhouette_area_weight=0.):
    mask = foreground[..., 0].float()
    side = mask.shape[-1]
    if monochrome:
        opacity = opacity_renderer(field, *camera_angles, side=side, steps=max(32, side))
        loss = .25 * F.mse_loss(opacity, mask) + mask_loss(opacity, mask)
    else:
        rgb, opacity = render_field(field, *camera_angles, side=side, steps=max(32, side), return_alpha=True,
                                    detach_rgb_weights=detach_render_opacity)
        color_error = (rgb - views).square()
        foreground_rgb = (color_error * foreground).sum() / (3 * foreground.sum()).clamp_min(1)
        loss = foreground_rgb + color_error.mean() + .25 * F.mse_loss(opacity, mask)
    if silhouette_weight:
        loss = loss + silhouette_weight * mask_loss(opacity, mask)
    if soft_iou_weight:
        loss = loss + soft_iou_weight * soft_iou_loss(opacity, mask)
    if silhouette_area_weight:
        loss = loss + silhouette_area_weight * excess_silhouette_area(opacity, mask)
    return loss

def source_training_loss(field, augmented_image, clean_image, silhouette_weight=0., *, soft_iou_weight=0.,
                         detach_render_opacity=False, monochrome=False, silhouette_area_weight=0., render_side=32):
    foreground = foreground_mask(clean_image)
    target = None
    if not monochrome:
        target = torch.where(foreground, augmented_image, clean_image.new_tensor(BACKGROUND))
        target = resize_rgb(target, render_side)
    foreground = resize_rgb(foreground.float(), render_side)
    return render_training_loss(field, target, foreground, ISO, silhouette_weight, soft_iou_weight=soft_iou_weight,
                                detach_render_opacity=detach_render_opacity, monochrome=monochrome,
                                silhouette_area_weight=silhouette_area_weight)

def opacity_field_loss(prediction, target):
    opacity, reference = prediction[..., 3], target[..., 3]
    difference = opacity - reference
    occupied = reference > 0
    squared = difference.square()
    return squared.mean() + .1 * difference.abs().mean() + (squared * occupied).sum() / occupied.sum().clamp_min(1)

def ray_profile_loss(prediction, target, camera_angles):
    """Compare cumulative ray opacity at each depth using training voxel targets."""
    side, steps = 24, 32
    xyz, delta = ray_samples(*camera_angles, side, steps, prediction.device)
    grid = xyz[..., [2, 1, 0]].reshape(1, side, side, steps, 3).expand(len(prediction), -1, -1, -1, -1)

    def opacity_profile(field):
        samples = F.grid_sample(field[..., 3].unsqueeze(1), grid, align_corners=True)[:, 0]
        inverse_spacing = (field.shape[1] - 1) / 2
        log_transmittance = torch.log1p(-samples.clamp(0, 1 - 1e-6))
        integrated = (log_transmittance * (delta.reshape(side, side, 1) * inverse_spacing)).cumsum(-1)
        return -integrated.expm1()

    actual, reference = opacity_profile(prediction), opacity_profile(target)
    ray_weights = .1 + reference[..., -1]
    return ((actual - reference).square().mean(-1) * ray_weights).sum() / ray_weights.sum()

def retained_object_loss(prediction, parent_prediction, retained):
    error = (prediction - parent_prediction).square()
    density_error = error[..., 3].mean(dim=(1, 2, 3))
    color_weight = parent_prediction[..., 3:]
    color_error = (error[..., :3].mean(-1, keepdim=True) * color_weight).sum(dim=(1, 2, 3, 4))
    color_error = color_error / color_weight.sum(dim=(1, 2, 3, 4)).clamp_min(1)
    return ((density_error + color_error) * retained).sum() / retained.sum().clamp_min(1)

def paired_shape_loss(prediction, target, object_ids):
    opacity = prediction[..., 3].flatten(1)
    reference = target[..., 3].flatten(1)

    def dice(against):
        overlap = (opacity * against).sum(dim=1)
        volume = (opacity + against).sum(dim=1)
        return 2 * overlap / volume.clamp_min(1e-8)

    different_subject = (object_ids != object_ids.flip(0)).to(opacity.dtype)
    violation = (.08 + dice(reference.flip(0)) - dice(reference)).relu()
    return (violation * different_subject).sum() / different_subject.sum().clamp_min(1)

def posed_training_fields(fields, camera_angles):
    # Map sample points from the model's fixed camera frame into the mesh's frame.
    transform = camera_basis(*camera_angles) @ camera_basis(*ISO).T
    transforms = fields.new_tensor(transform).expand(len(fields), -1, -1)
    return rotate_fields(fields, transforms)

def mirror_training_fields(fields):
    right = fields.new_tensor(camera_basis(*ISO)[:, 0])
    transform = torch.eye(3, device=fields.device, dtype=fields.dtype) - 2 * torch.outer(right, right)
    return rotate_fields(fields, transform.expand(len(fields), -1, -1))

def shift_field(field, world_shift):
    opacity = field[..., 3:]
    packed = torch.cat((field[..., :3] * opacity, opacity), dim=-1).permute(0, 4, 1, 2, 3)
    affine = torch.eye(3, 4, device=field.device, dtype=field.dtype).repeat(len(field), 1, 1)
    affine[..., 3] = -world_shift.flip(-1)
    grid = F.affine_grid(affine, packed.shape, align_corners=True)
    shifted = F.grid_sample(packed, grid, align_corners=True).permute(0, 2, 3, 4, 1)
    opacity = shifted[..., 3:]
    return torch.cat((shifted[..., :3] / opacity.clamp_min(1e-8), opacity), dim=-1)

def source_world_shift(shifts):
    source_axes = shifts.new_tensor(camera_basis(*ISO)[:, :2])
    return 2.16 * shifts @ source_axes.T

def shift_training_targets(source, field, view, shifts, view_angles):
    """Translate a field and its orthographic training renders by the same world displacement."""
    world_shift = source_world_shift(shifts)
    view_axes = source.new_tensor(camera_basis(*view_angles)[:, :2])
    view_shift = (world_shift @ view_axes) / 2.16
    background = source.new_tensor(BACKGROUND)
    source = translate(source - background, shifts) + background
    view = translate(view - background, view_shift) + background
    return source, shift_field(field, world_shift), view

def label_comparison_columns(canvas, cameras=NOVEL):
    from PIL import Image, ImageDraw, ImageFont

    tile = COMPARISON_TILE
    header = COMPARISON_HEADER
    labeled = Image.new('RGB', (canvas.width, canvas.height + header), '#f8fafc')
    labeled.paste(canvas, (0, header))
    draw = ImageDraw.Draw(labeled)
    font = ImageFont.load_default(size=15)
    line, strong, muted = '#cbd5e1', '#172334', '#46566a'
    draw.text((tile // 2, header // 2), 'Input image', font=font, fill=strong, anchor='mm')
    for index, (yaw, pitch) in enumerate(cameras):
        left = tile * (1 + 2 * index)
        center = left + tile
        draw.line((left, 0, left, header - 1), fill=line)
        draw.text((center, 16), f'View {index + 1} · yaw {yaw:g}°, pitch {pitch:+g}°',
                  font=font, fill=strong, anchor='mm')
        draw.text((left + tile // 2, 42), 'Reference', font=font, fill=muted, anchor='mm')
        draw.text((center + tile // 2, 42), 'Prediction', font=font, fill=muted, anchor='mm')
        draw.line((center, 29, center, header - 1), fill=line)
    draw.line((0, header - 1, canvas.width, header - 1), fill=line)
    return labeled

def compare_field_to_mesh(field, targets, *, monochrome=False):
    intersections, unions, squared, pixels = 0, 0, 0., 0
    tiles, references, predictions = [], [], []
    side = targets.shape[1]
    for camera, target in zip(NOVEL, targets):
        rgb, alpha = render_field(field, *camera, side=side, steps=side, return_alpha=True)
        rgb, alpha = rgb[0].cpu().numpy(), alpha[0].cpu().numpy()
        truth = target[..., 3] >= .5
        predicted = alpha >= .5
        references.append(truth)
        predictions.append(predicted)
        intersections += np.logical_and(truth, predicted).sum()
        unions += np.logical_or(truth, predicted).sum()
        if not monochrome:
            squared += (((rgb - target[..., :3]) ** 2) * truth[..., None]).sum()
            pixels += truth.sum() * 3
        else:
            gray = MONOCHROME_GRAY * alpha + MONOCHROME_BACKGROUND * (1 - alpha)
            rgb = np.broadcast_to(gray[..., None], rgb.shape)
        reference_color = MONOCHROME_GRAY if monochrome else None
        tiles.extend([np.uint8(np.clip(composite(target, reference_color), 0, 1) * 255),
                      np.uint8(np.clip(rgb, 0, 1) * 255)])
    scores = dict(silhouette_iou=float(intersections / max(unions, 1)))
    if not monochrome:
        scores['foreground_rgb_rmse'] = float(math.sqrt(squared / max(pixels, 1)))
    return scores, tiles, references, predictions

def mean_quality(rows):
    return {key: float(np.mean([row[key] for row in rows]))
            for key in ('silhouette_iou', 'foreground_rgb_rmse') if key in rows[0]}

def save_comparison(panels, path):
    from PIL import Image, ImageDraw

    tile = COMPARISON_TILE
    canvas = Image.new('RGB', (tile * (1 + 2 * len(NOVEL)), len(panels) * COMPARISON_ROW), 'white')
    draw = ImageDraw.Draw(canvas)
    for row, (name, tiles) in enumerate(panels):
        top = row * COMPARISON_ROW
        draw.text((2, top), name, fill='black')
        for column, pixels in enumerate(tiles):
            canvas.paste(Image.fromarray(pixels).resize((tile, tile)), (column * tile, top + 20))
    label_comparison_columns(canvas).save(path)


def evaluate_seen(model, directory, source, images, names, retained):
    """Render a fixed sample from the trained meshes without feeding it into the gate."""
    if 0 < retained < len(names):
        indices = [*np.linspace(0, retained - 1, min(4, retained), dtype=int),
                   *np.linspace(retained, len(names) - 1, min(4, len(names) - retained), dtype=int)]
    else:
        indices = np.linspace(0, len(names) - 1, min(8, len(names)), dtype=int).tolist()
    data = torch.load(source, map_location='cpu', mmap=True, weights_only=False)
    available = dict((name, row) for row, name in distinct_training_rows(data['specs']))
    objects = source_objects(ROOT, data, rows=[available[names[index]] for index in indices])
    panels, rows = [], []
    side = 64 if model.output_side == MAX_FIELD_SIDE else 32
    model.eval()
    with torch.no_grad():
        for index, obj in zip(indices, objects, strict=True):
            image = images[index:index + 1]
            targets = np.stack([render_mesh(obj, *camera, side) for camera in NOVEL])
            scores, tiles, _, _ = compare_field_to_mesh(model(image), targets, monochrome=model.monochrome)
            name = names[index]
            rows.append(dict(name=name, **scores))
            panels.append((name, [np.uint8(image[0].cpu().numpy().clip(0, 1) * 255), *tiles]))
            del obj
    save_comparison(panels, directory / 'seen-comparison.png')
    return dict(**mean_quality(rows), objects=rows)


def evaluate(model, device, directory, *, source_scale_fraction=0.):
    rows, panels = [], []
    reference_masks, prediction_masks = [], []
    detail_scores = []
    target_sides = (32, 64) if model.output_side == MAX_FIELD_SIDE else (32,)
    scaled_scores = {scale: [] for scale in (1 - source_scale_fraction, 1 + source_scale_fraction)} if source_scale_fraction else {}
    model.eval()
    with torch.no_grad():
        for name, source, targets, *detail_targets in validation(model.input_side, target_sides=target_sides):
            x = torch.tensor(composite(source), dtype=torch.float32, device=device)[None]
            prediction = model(x)
            scores, tiles, object_references, object_predictions = compare_field_to_mesh(
                prediction, targets, monochrome=model.monochrome,
            )
            if detail_targets:
                detail, tiles, _, _ = compare_field_to_mesh(prediction, detail_targets[0], monochrome=model.monochrome)
                detail_scores.append(detail)
            rows.append(dict(name=name, **scores))
            panels.append((name, [np.uint8(np.clip(composite(source), 0, 1) * 255), *tiles]))
            reference_masks.append(object_references)
            prediction_masks.append(object_predictions)
            if scaled_scores:
                alpha = x.new_tensor(source[..., 3:])[None]
                for scale, measurements in scaled_scores.items():
                    scaled, _ = scale_source_inputs(x, alpha, x.new_tensor([scale]))
                    scores, _, _, _ = compare_field_to_mesh(model(scaled), targets, monochrome=model.monochrome)
                    measurements.append(scores)
    save_comparison(panels, directory / 'unseen-comparison.png')
    metrics = dict(**mean_quality(rows), swapped_source_iou=swapped_source_iou(reference_masks, prediction_masks),
                   objects=rows)
    if detail_scores:
        metrics['detail_view_silhouette_iou'] = mean_quality(detail_scores)['silhouette_iou']
    if model.monochrome:
        metrics['silhouette_area_ratio'] = float(
            np.asarray(prediction_masks).sum() / max(np.asarray(reference_masks).sum(), 1)
        )
    if scaled_scores:
        metrics['source_scales'] = [dict(scale=scale, **mean_quality(scores)) for scale, scores in scaled_scores.items()]
    return metrics

def swapped_source_iou(reference_masks, prediction_masks):
    """Score every wrong source against each object's reference at the same cameras."""
    references = np.asarray(reference_masks)[:, None]
    predictions = np.asarray(prediction_masks)[None, :]
    intersections = (references & predictions).sum(axis=(2, 3, 4))
    unions = (references | predictions).sum(axis=(2, 3, 4))
    off_diagonal = ~np.eye(len(references), dtype=bool)
    return float((intersections / np.maximum(unions, 1))[off_diagonal].mean())

def source_diagnostic(metrics):
    if 'swapped_source_iou' not in metrics:
        return ''
    swapped = metrics['swapped_source_iou']
    delta = metrics['silhouette_iou'] - swapped
    return f'Wrong-source silhouette IoU: {swapped:.3f}. Matched minus wrong-source IoU: {delta:+.3f}.'

def area_diagnostic(metrics):
    ratio = metrics.get('silhouette_area_ratio')
    return '' if ratio is None else f'Predicted silhouettes cover {ratio:.2f}× the reference area.'

def detail_diagnostic(metrics):
    score = metrics.get('detail_view_silhouette_iou')
    return '' if score is None else f'The 64 × 64 comparison views score {score:.4f} silhouette IoU. The gate uses 32 × 32 views.'

def scale_diagnostic(metrics):
    sentences = []
    for row in metrics.get('source_scales', ()):
        text = f"At {row['scale']:.0%} input scale, silhouette IoU is {row['silhouette_iou']:.3f}."
        if 'foreground_rgb_rmse' in row:
            text += f" Foreground RGB RMSE is {row['foreground_rgb_rmse']:.3f}."
        sentences.append(text)
    return ' '.join(sentences)

def write_report(directory, metrics):
    has_color = 'foreground_rgb_rmse' in metrics
    columns = ['<th>Unseen object</th>', '<th>Silhouette IoU</th>']
    summary = f"Mean silhouette IoU is {metrics['silhouette_iou']:.3f}."
    if has_color:
        columns.append('<th>Foreground RGB RMSE</th>')
        summary += f" Mean foreground RGB RMSE is {metrics['foreground_rgb_rmse']:.3f}."
    rows = []
    for row in metrics['objects']:
        cells = [f"<td>{row['name']}</td>", f"<td>{row['silhouette_iou']:.3f}</td>"]
        if has_color:
            cells.append(f"<td>{row['foreground_rgb_rmse']:.3f}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")
    html = ("<h1>Unseen object reconstruction</h1>"
            f"<p>{summary}</p><p>{source_diagnostic(metrics)} {area_diagnostic(metrics)}</p>"
            "<img src=\"unseen-comparison.png\" style=\"max-width:100%\">"
            f"<table><thead><tr>{''.join(columns)}</tr></thead><tbody>{''.join(rows)}</tbody></table>")
    if metrics.get('source_scales'):
        html += f'<p>{scale_diagnostic(metrics)}</p>'
    if metrics.get('detail_view_silhouette_iou') is not None:
        html += f'<p>{detail_diagnostic(metrics)}</p>'
    if 'seen' in metrics:
        seen = metrics['seen']
        html += (
            '<h2>Seen object reconstruction</h2>'
            f"<p>The {len(seen['objects'])} displayed training objects average "
            f"{seen['silhouette_iou']:.3f} silhouette IoU.</p>"
            '<img src="seen-comparison.png" style="max-width:100%" alt="Seen object comparisons">'
        )
    (directory / 'standard_report_format.html').write_text(html)

def write_notebook(directory, recipe, metrics):
    number = int(directory.name)
    report_path = directory.relative_to(HERE).as_posix()
    gate = 'Baseline' if recipe['parent'] is None else ('Passed' if recipe['quality_accepted'] else 'Failed')
    has_color = 'foreground_rgb_rmse' in metrics
    labels = ['Object', 'Silhouette IoU ↑']
    alignment = ['---', '---:']
    if has_color:
        labels.append('Foreground RGB RMSE ↓')
        alignment.append('---:')
    table = ['| ' + ' | '.join(row) + ' |' for row in (labels, alignment)]
    for row in [dict(name='Mean', **metrics), *metrics['objects']]:
        cells = [row['name'], f"{row['silhouette_iou']:.3f}"]
        if has_color:
            cells.append(f"{row['foreground_rgb_rmse']:.3f}")
        if row['name'] == 'Mean':
            cells = [f'**{cell}**' for cell in cells]
        table.append('| ' + ' | '.join(cells) + ' |')

    sections = {
        'experiment': (
            f'# Experiment {number} · Image to radiance field\n\n'
            f"Trained on {len(recipe['training_objects'])} objects for {recipe['steps']:,} steps "
            f"with {recipe['parameter_count']:,} parameters. "
            f"Evaluated on {len(metrics['objects'])} held-out objects from three novel camera angles."
        ),
        'quality-gate': '## Unseen object quality\n\n' + f'**{gate}**\n\n' + '\n'.join(table)
        + f'\n\n{source_diagnostic(metrics)}',
        'reconstruction': (
            '## Unseen object reconstruction\n\n'
            'Each row shows the source image, then the mesh reference and predicted field render '
            'side by side for each novel view.\n\n'
            f'[Open the full report]({report_path}/standard_report_format.html) · '
            f'[Open the comparison image]({report_path}/unseen-comparison.png)\n\n'
            f'![Source, reference, and reconstruction comparison]({report_path}/unseen-comparison.png)'
        ),
    }
    if recipe.get('monochrome'):
        sections['quality-gate'] += (
            '\n\nAcceptance requires strictly higher mean silhouette IoU than the parent.'
            f' {area_diagnostic(metrics)}'
        )
    if recipe.get('input_side', 64) > 64:
        side, voxels = recipe['input_side'], recipe['output_side']
        sections['experiment'] += (
            f'\n\nNative RGB input is {side} × {side}. The output field is {voxels}³ voxels. '
            'The held-out silhouette gate uses the same 32 × 32 reference views as the parent.'
        )
    if metrics.get('source_scales'):
        sections['reconstruction'] += f'\n\n{scale_diagnostic(metrics)}'
    if metrics.get('detail_view_silhouette_iou') is not None:
        sections['reconstruction'] += f'\n\n{detail_diagnostic(metrics)}'
    if 'seen' in metrics:
        seen = metrics['seen']
        sections['seen-reconstruction'] = (
            '## Seen object reconstruction\n\n'
            f"The {len(seen['objects'])} displayed training objects average "
            f"{seen['silhouette_iou']:.3f} silhouette IoU.\n\n"
            f'![Seen object input, reference, and reconstruction]({report_path}/seen-comparison.png)'
        )
    notebook = {
        'cells': [
            {'cell_type': 'markdown', 'id': name, 'metadata': {}, 'source': content.splitlines(keepends=True)}
            for name, content in sections.items()
        ],
        'metadata': {},
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    (HERE / f'{number:06d}.ipynb').write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=12)
    parser.add_argument('--color-output', action='store_true', help='Opt into the earlier RGB training path')
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--number', type=int, default=1)
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--diverse-growth', action='store_true', help='Choose new meshes by silhouette diversity')
    parser.add_argument('--adapter', type=int, default=0)
    parser.add_argument('--grow', type=int, default=0, help='Append a spatial refinement block of this width')
    parser.add_argument('--fine-grow', type=int, default=0, help='Append a block at the finer grid resolution')
    parser.add_argument('--pixel-grow', type=int, default=0, help='Append a block conditioned on local input pixels')
    parser.add_argument('--widen-pixel', type=int, default=0, help='Add hidden channels to the last pixel block')
    parser.add_argument('--attention-grow', type=int, default=0, help='Add field queries that attend to image patches')
    parser.add_argument('--output-grow', type=int, default=0, help='Append a block after the accepted field output')
    parser.add_argument('--large-refinement', action='store_true',
                        help='Add the native 128-pixel transformer and 32³ opacity decoder')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--input-side', type=int, help='Native source-image side for the new output block')
    parser.add_argument('--interpolate-opacity', action='store_true',
                        help='Interpolate opacity before correcting it for the new output-grid spacing')
    parser.add_argument('--output-side', type=int, help='Grid side for the appended output block')
    parser.add_argument('--mask-weight', type=float, default=0, help='Supervise a foreground mask in the new pixel block')
    parser.add_argument('--mask-support', action='store_true', help='Allow the learned source mask to suppress opacity')
    parser.add_argument('--project-source-color', action='store_true',
                        help='Allow visible source colors to guide front-facing voxels through the learned mask')
    parser.add_argument('--foreground-opacity', action='store_true',
                        help='Allow the learned source silhouette to add opacity near the subject center')
    parser.add_argument('--freeze-parent', action='store_true', help='Train only appended parameters or the widened block')
    parser.add_argument('--parent-pixel-lr-scale', type=float, default=0.,
                        help='Fine-tune the last inherited pixel block at a fraction of the new block learning rate')
    parser.add_argument('--average-tail', action='store_true', help='Average trainable weights over the final half of training')
    parser.add_argument('--field-side', type=int, help='Grid side length, defaulting to the parent resolution')
    parser.add_argument('--render-weight', type=float, default=0)
    parser.add_argument('--field-weight', type=float, default=1.,
                        help='Weight of direct field supervision relative to rendered views')
    parser.add_argument('--source-weight', type=float, default=0)
    parser.add_argument('--silhouette-weight', type=float, default=0)
    parser.add_argument('--soft-iou-weight', type=float, default=0,
                        help='Add silhouette overlap loss on rendered training views')
    parser.add_argument('--silhouette-area-weight', type=float, default=0.,
                        help='Penalize projected opacity beyond the reference silhouette area')
    parser.add_argument('--detach-render-opacity', action='store_true',
                        help='Use only field and silhouette losses to supervise render opacity')
    parser.add_argument('--ray-profile-weight', type=float, default=0)
    parser.add_argument('--ray-teacher-side', type=int, default=0,
                        help='Use a separate finer field grid for ray-depth supervision')
    parser.add_argument('--pool-field-target', action='store_true',
                        help='Pool voxel coverage and opacity-weighted color when downsampling the training target')
    parser.add_argument('--pool-opacity-fraction', type=float, default=1.,
                        help='Fraction of pooled opacity to use while keeping fully pooled color')
    parser.add_argument('--replay-weight', type=float, default=0,
                        help='Preserve accepted predictions on retained objects when adding one pixel block')
    parser.add_argument('--shape-margin-weight', type=float, default=0.,
                        help='Require better opacity overlap with the matching mesh than with the other batch mesh')
    parser.add_argument('--pose-probability', type=float, default=0)
    parser.add_argument('--jittered-pose-probability', type=float, default=0.,
                        help='Render a random nearby source angle from the finer target field')
    parser.add_argument('--max-shift-fraction', type=float, default=0)
    parser.add_argument('--source-scale-fraction', type=float, default=0.,
                        help='Vary source image scale without rescaling the reconstruction target')
    parser.add_argument('--matte-probability', type=float, default=0)
    parser.add_argument('--patterned-background-probability', type=float, default=0.,
                        help='Use the multistyle backdrop generator on some non-matte inputs')
    parser.add_argument('--color-variant-probability', type=float, default=0.,
                        help='Sample a rendered material variant for a mesh when one is available')
    parser.add_argument('--source-degradation-probability', type=float,
                        help='Corrupt some source inputs and keep clean targets (default 0.35 with multiple objects)')
    parser.add_argument('--mirror-probability', type=float, default=0,
                        help='Mirror source, field, and novel view together on a training batch')
    parser.add_argument('--random-ray-probability', type=float, default=0,
                        help='Sample ray-profile training cameras around the object')
    parser.add_argument('--new-pair-probability', type=float, default=0,
                        help='Probability of pairing one new and one retained mesh in a training batch')
    parser.add_argument('--learning-rate', type=float, default=.0005)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--source-dataset', type=Path, default=Path(SOURCE_DATASET))
    parser.add_argument('--new-object-offset', type=int, default=0)
    args = parser.parse_args()
    if args.source_degradation_probability is None:
        args.source_degradation_probability = DEFAULT_SOURCE_DEGRADATION_PROBABILITY if args.count > 1 else 0.
    if min(args.count, args.steps, args.number, args.batch_size) < 1 or min(args.grow, args.fine_grow, args.pixel_grow, args.widen_pixel,
                                                          args.attention_grow, args.output_grow,
                                                          args.render_weight, args.source_weight, args.field_weight,
                                                          args.silhouette_weight, args.ray_profile_weight,
                                                          args.replay_weight, args.mask_weight, args.soft_iou_weight,
                                                          args.shape_margin_weight, args.silhouette_area_weight) < 0:
        parser.error('Counts and steps must be positive, and growth and render weights nonnegative')
    if not 0 <= args.pose_probability <= 1 or (args.pose_probability and not args.source_weight):
        parser.error('Pose probability must be in [0, 1] and requires source-camera supervision')
    if not 0 <= args.jittered_pose_probability <= 1 or (args.jittered_pose_probability and not (
        args.source_weight and args.ray_teacher_side
    )):
        parser.error('Jittered pose probability must be in [0, 1] and requires source supervision and a finer target')
    if not 0 <= args.max_shift_fraction <= .25:
        parser.error('Maximum shift must be between 0 and .25 of image width or height')
    if not 0 <= args.source_scale_fraction <= .3:
        parser.error('Source scale fraction must be between 0 and .3')
    if not 0 <= args.matte_probability <= 1:
        parser.error('Matte probability must be in [0, 1]')
    if not 0 <= args.patterned_background_probability <= 1:
        parser.error('Patterned background probability must be in [0, 1]')
    if not 0 <= args.color_variant_probability <= 1:
        parser.error('Color variant probability must be in [0, 1]')
    if not 0 <= args.source_degradation_probability <= 1 or (args.source_degradation_probability and args.count < 2):
        parser.error('Source degradation probability must be in [0, 1] and requires at least two training objects')
    if not 0 <= args.mirror_probability <= 1:
        parser.error('Mirror probability must be between 0 and 1')
    if not 0 <= args.random_ray_probability <= 1 or (args.random_ray_probability and not args.ray_profile_weight):
        parser.error('Random ray probability must be between 0 and 1 and requires ray-profile supervision')
    if not 0 <= args.pool_opacity_fraction <= 1 or (args.pool_opacity_fraction != 1 and not args.pool_field_target):
        parser.error('Pooled opacity fraction must be between 0 and 1 and requires pooled field targets')
    if not 0 <= args.new_pair_probability <= 1:
        parser.error('New pair probability must be in [0, 1]')
    if args.ray_teacher_side not in (0, 32, 64) or (args.ray_teacher_side and not args.ray_profile_weight):
        parser.error('Ray teacher side must be 0, 32, or 64 and requires ray-profile supervision')
    if args.new_object_offset < 0:
        parser.error('New object offset must be nonnegative')
    old = None
    widths = []
    fine_widths = []
    pixel_widths = []
    mask_blocks = []
    support_blocks = []
    color_blocks = []
    foreground_blocks = []
    attention_widths = []
    output_blocks = []
    parent_side = 16
    adapter = args.adapter
    if args.parent:
        parent_recipe = json.loads((args.parent.parent / 'recipe.json').read_text())
        if not parent_recipe['quality_accepted']:
            parser.error('Continue from an accepted checkpoint')
        old = torch.load(args.parent, map_location='cpu', weights_only=True, mmap=True)
        widths = list(old.get('refinement_widths', ()))
        fine_widths = list(old.get('fine_widths', ()))
        pixel_widths = list(old.get('pixel_widths', ()))
        mask_blocks = list(old.get('mask_blocks', ()))
        support_blocks = list(old.get('support_blocks', ()))
        color_blocks = list(old.get('color_blocks', ()))
        foreground_blocks = list(old.get('foreground_blocks', ()))
        attention_widths = list(old.get('attention_widths', ()))
        output_blocks = list(old.get('output_blocks', ()))
        parent_side = old.get('field_side', 16)
        adapter = old.get('adapter', 0) or adapter
    if args.grow:
        widths.append(args.grow)
    if args.fine_grow:
        fine_widths.append(args.fine_grow)
    if args.pixel_grow:
        pixel_widths.append(args.pixel_grow)
    if args.attention_grow:
        if args.attention_grow % 4 or args.grow or args.fine_grow or args.pixel_grow or args.widen_pixel:
            parser.error('Attention width must be a multiple of four and grow on its own')
        attention_widths.append(args.attention_grow)
    old_pixel_width = None
    if args.widen_pixel:
        if not pixel_widths or args.grow or args.fine_grow or args.pixel_grow:
            parser.error('Pixel widening requires a parent pixel block and cannot be combined with appending blocks')
        old_pixel_width = pixel_widths[-1]
        pixel_widths[-1] += args.widen_pixel
    if args.mask_weight:
        if not args.pixel_grow:
            parser.error('Mask supervision requires a new pixel refinement block')
        mask_blocks.append(len(pixel_widths) - 1)
    if args.mask_support:
        if not args.mask_weight:
            parser.error('Mask support requires training a foreground mask in a new pixel block')
        support_blocks.append(len(pixel_widths) - 1)
    if args.project_source_color:
        if not args.mask_weight:
            parser.error('Source color projection requires training a foreground mask in a new pixel block')
        color_blocks.append(len(pixel_widths) - 1)
    if args.foreground_opacity:
        if not args.mask_weight:
            parser.error('Foreground opacity requires training a foreground mask in a new pixel block')
        foreground_blocks.append(len(pixel_widths) - 1)
    field_side = args.field_side if args.field_side is not None else parent_side
    if not parent_side <= field_side <= 32 or (fine_widths and field_side == 16):
        parser.error('Grid resolution must preserve the parent and be 16–32, with fine blocks above 16')
    inherited_large = bool(old and old.get('large_refinement'))
    large_refinement = inherited_large or args.large_refinement
    if args.large_refinement and (inherited_large or output_blocks or field_side > LargeOpacityRefinement.side):
        parser.error('Large refinement requires a parent without an extra output decoder')
    if large_refinement and args.color_output:
        parser.error('Large refinement predicts monochrome fields')
    model_byte_limit = LARGE_MODEL_BYTES if large_refinement else MODEL_BYTES
    output_side = output_blocks[-1][1] if output_blocks else (
        LargeOpacityRefinement.side if large_refinement else field_side
    )
    parent_input_side = max((64, *(block[2] for block in output_blocks if len(block) >= 3)))
    if args.interpolate_opacity and not args.output_grow:
        parser.error('Opacity interpolation requires an appended output block')
    if args.input_side is not None and (
        not args.output_grow or not parent_input_side <= args.input_side <= 256 or args.input_side % 8
    ):
        parser.error('Input growth requires an output block and a multiple of eight from the parent input side through 256')
    if args.output_grow:
        if args.output_side is None or not output_side <= args.output_side <= MAX_FIELD_SIDE:
            parser.error(f'Output growth requires a side length between the previous output and {MAX_FIELD_SIDE}')
        output_side = args.output_side
        image_side = args.input_side if args.input_side is not None else parent_input_side
        block = (args.output_grow, output_side)
        if image_side > 64 or args.interpolate_opacity:
            block += (image_side,)
        if args.interpolate_opacity:
            block += (True,)
        output_blocks.append(block)
    elif args.output_side is not None:
        parser.error('An output side requires an appended output block')
    if args.freeze_parent and (old is None or not (args.grow or args.fine_grow or args.pixel_grow
                                                  or args.widen_pixel or args.attention_grow or args.output_grow
                                                  or args.large_refinement)):
        parser.error('Freezing the parent requires a checkpoint and an appended or widened block')
    if not 0 <= args.parent_pixel_lr_scale <= 1 or (args.parent_pixel_lr_scale and not (
        args.freeze_parent and args.pixel_grow and len(pixel_widths) >= 2
    )):
        parser.error('A reduced parent pixel learning rate requires an inherited pixel block and a newly appended one')
    if args.replay_weight and not (
        args.freeze_parent and args.pixel_grow and not (args.grow or args.fine_grow)
        and not (args.output_grow or args.parent_pixel_lr_scale) and field_side == parent_side
    ):
        parser.error('Replay requires adding only one pixel block to a frozen parent at the same resolution')
    parent_names = old['training_objects'] if old is not None else ()
    if args.diverse_growth and (not 0 < len(parent_names) < args.count or args.new_object_offset):
        parser.error('Diverse growth requires new and retained objects and no catalog offset')
    if args.new_pair_probability and (args.batch_size != 2 or not 0 < len(parent_names) < args.count):
        parser.error('Pair sampling requires batch size two and both retained and newly added training objects')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    monochrome = not args.color_output
    loss_for_field = opacity_field_loss if monochrome else field_loss
    model = ImageToField(adapter, widths, field_side, fine_widths, pixel_widths, mask_blocks,
                         attention_widths, output_blocks, support_blocks, color_blocks, foreground_blocks,
                         monochrome=monochrome, large_refinement=large_refinement)
    tuned_block = None
    tensor_bytes = sum(value.numel() * value.element_size() for value in model.state_dict().values())
    if tensor_bytes >= model_byte_limit:
        parser.error(f'Model tensors exceed the {model_byte_limit:,}-byte checkpoint cap')
    if old is not None:
        parent_state = old['model']
        if old_pixel_width is not None:
            parent_state = widen_pixel_state(parent_state, model, len(pixel_widths) - 1, old_pixel_width)
        missing, unexpected = model.load_state_dict(parent_state, strict=False)
        allowed = ['adapter.']
        if args.grow:
            allowed.append(f'refinements.{len(widths) - 1}.')
        if args.fine_grow:
            allowed.append(f'fine_refinements.{len(fine_widths) - 1}.')
        if args.pixel_grow:
            allowed.append(f'pixel_refinements.{len(pixel_widths) - 1}.')
        if args.attention_grow:
            allowed.append(f'field_attention.{len(attention_widths) - 1}.')
        if args.output_grow:
            allowed.append(f'output_refinements.{len(output_blocks) - 1}.')
        if args.large_refinement:
            allowed.append('large_refinement.')
        if unexpected or any(not key.startswith(tuple(allowed)) for key in missing):
            raise ValueError((missing, unexpected))
        if model.adapter is not None and any(key.startswith('adapter.') for key in missing):
            nn.init.zeros_(model.adapter[-1].weight)
            nn.init.zeros_(model.adapter[-1].bias)
        if args.freeze_parent:
            new_parameters = set(missing)
            widened_prefix = f'pixel_refinements.{len(pixel_widths) - 1}.' if args.widen_pixel else None
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(name in new_parameters or bool(widened_prefix and name.startswith(widened_prefix)))
            if args.parent_pixel_lr_scale:
                tuned_block = model.pixel_refinements[-2]
                tuned_block.requires_grad_(True)
    directory=HERE/'data'/f'{args.number:06d}'; directory.mkdir(parents=True,exist_ok=False)
    images, fields, views, names, ray_teacher, variants = load_training(
        args.count, ROOT / args.source_dataset, parent_names, args.new_object_offset, output_side,
        args.ray_teacher_side, diverse_growth=args.diverse_growth, pool_field_target=args.pool_field_target,
        pool_opacity_fraction=args.pool_opacity_fraction,
        use_color_variants=bool(args.color_variant_probability),
        input_side=model.input_side,
    )
    if old is not None and old['training_objects'] != names[:len(old['training_objects'])]:
        raise ValueError('The training data must retain the parent objects in order')
    device = torch.device(args.device)
    model.to(device).train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    parameter_groups = trainable
    if tuned_block is not None:
        tuned_parameters = list(tuned_block.parameters())
        tuned_ids = {id(parameter) for parameter in tuned_parameters}
        parameter_groups = [
            {'params': [parameter for parameter in trainable if id(parameter) not in tuned_ids]},
            {'params': tuned_parameters, 'lr': args.learning_rate * args.parent_pixel_lr_scale},
        ]
    optim = torch.optim.AdamW(parameter_groups, lr=args.learning_rate)
    trained_pixel_blocks = [model.pixel_refinements[-1]] if args.pixel_grow else []
    if tuned_block is not None:
        trained_pixel_blocks.append(tuned_block)
    projection_gains = [
        (gain, maximum)
        for block in trained_pixel_blocks
        for gain, maximum in ((block.support_gain, 4), (block.source_color_gain, 1), (block.foreground_gain, 4))
        if gain is not None
    ]
    images, fields, views = images.to(device), fields.to(device), views.to(device)
    if variants is not None:
        variant_rows, variant_counts = (part.to(device) for part in variants)
    if ray_teacher is not None:
        ray_teacher = ray_teacher.to(device)
    if args.source_degradation_probability:
        donor_images = images[:len(names)]
        donor_masks = foreground_mask(donor_images).to(images.dtype)
        donors = torch.cat((donor_images * donor_masks, donor_masks), dim=-1)
        donor_ids = torch.arange(len(names), device=device)
        degradation_generator = torch.Generator(device=device).manual_seed(args.seed + 24593)
        degradation_recipe = dict(SOURCE_DEGRADATION_RECIPE, clean_probability=1 - args.source_degradation_probability)
    render_side = min(64, max(32, output_side * 2)) if model.input_side > 64 else 32
    render_views = resize_rgb(views, render_side)
    averages = []
    average_start = args.steps // 2
    paired_batches = 0
    random_ray_cameras = camera_draws(args.steps, args.seed + 7937, 65) if args.random_ray_probability else ()
    ray_camera_choice = random.Random(args.seed + 9937)
    for step in range(args.steps):
        if args.new_pair_probability and random.random() < args.new_pair_probability:
            retained_id = torch.randint(len(parent_names), (1,), device=device)
            new_id = torch.randint(len(parent_names), len(names), (1,), device=device)
            ids = torch.cat((retained_id, new_id))
            paired_batches += 1
        else:
            ids = torch.randint(len(names), (args.batch_size,), device=device)
        rows = ids
        if variants is not None:
            slots = (torch.rand(len(ids), device=device) * variant_counts[ids]).long() + 1
            use_variant = torch.rand(len(ids), device=device) < args.color_variant_probability
            rows = torch.where(use_variant, variant_rows[ids, slots], ids)
        angle = step % len(NOVEL)
        jittered = args.jittered_pose_probability > 0 and random.random() < args.jittered_pose_probability
        posed = jittered or (args.pose_probability > 0 and random.random() < args.pose_probability)
        source_camera = NOVEL[angle]
        if jittered:
            source_camera = (ISO[0] + random.uniform(-18, 18), ISO[1] + random.uniform(-9, 9))
            clean_image = render_field(ray_teacher[rows], *source_camera, side=images.shape[1], steps=48)
        else:
            clean_image = views[rows, angle] if posed else images[rows]
        target_field = posed_training_fields(fields[rows], source_camera) if posed else fields[rows]
        reference_view = render_views[rows, angle]
        camera_angles = ISO if posed else NOVEL[angle]
        mirrored = args.mirror_probability > 0 and random.random() < args.mirror_probability
        if mirrored:
            clean_image = clean_image.flip(2)
            target_field = mirror_training_fields(target_field)
            reference_view = reference_view.flip(2)
            camera_angles = (2 * ISO[0] - camera_angles[0], camera_angles[1])
        if args.max_shift_fraction:
            shifts = (2 * torch.rand(len(ids), 2, device=device) - 1) * args.max_shift_fraction
            clean_image, target_field, reference_view = shift_training_targets(
                clean_image, target_field, reference_view, shifts, camera_angles,
            )
        x, y, target_view, foreground = augment(
            clean_image, target_field, reference_view, args.matte_probability,
            patterned_background_probability=args.patterned_background_probability,
        )
        model_source = x
        source_mask = foreground_mask(clean_image).to(x.dtype)
        if args.source_scale_fraction:
            scales = 1 + (2 * torch.rand(len(ids), device=device) - 1) * args.source_scale_fraction
            model_source, source_mask = scale_source_inputs(model_source, source_mask, scales)
        if args.source_degradation_probability:
            donor_weights = (ids[:, None] != donor_ids).to(x.dtype)
            model_source, _ = degrade_sources(
                model_source, source_mask, donors, donor_weights, degradation_generator,
                recipe=degradation_recipe,
            )
        if args.mask_weight and args.replay_weight:
            pred, parent_prediction, mask_logits = model(model_source, return_parent=True, return_mask=True)
        elif args.mask_weight:
            pred, mask_logits = model(model_source, return_mask=True)
        elif args.replay_weight:
            pred, parent_prediction = model(model_source, return_parent=True)
        else:
            pred = model(model_source)
        loss = args.field_weight * loss_for_field(pred, y)
        if args.shape_margin_weight:
            loss = loss + args.shape_margin_weight * paired_shape_loss(pred, y, ids)
        if args.render_weight and not posed:
            loss = loss + args.render_weight * render_training_loss(
                pred, target_view, foreground, camera_angles, args.silhouette_weight,
                soft_iou_weight=args.soft_iou_weight,
                detach_render_opacity=args.detach_render_opacity,
                monochrome=monochrome,
                silhouette_area_weight=args.silhouette_area_weight,
            )
        if args.source_weight:
            loss = loss + args.source_weight * source_training_loss(
                pred, x, clean_image, args.silhouette_weight,
                soft_iou_weight=args.soft_iou_weight,
                detach_render_opacity=args.detach_render_opacity,
                monochrome=monochrome,
                silhouette_area_weight=args.silhouette_area_weight,
                render_side=render_side,
            )
        if args.ray_profile_weight:
            depth_target = y if ray_teacher is None else ray_teacher[rows]
            if ray_teacher is not None:
                if posed:
                    depth_target = posed_training_fields(depth_target, source_camera)
                if mirrored:
                    depth_target = mirror_training_fields(depth_target)
                if args.max_shift_fraction:
                    depth_target = shift_field(depth_target, source_world_shift(shifts))
            ray_camera = camera_angles
            if random_ray_cameras and ray_camera_choice.random() < args.random_ray_probability:
                ray_camera = random_ray_cameras[step]
            loss = loss + args.ray_profile_weight * ray_profile_loss(pred, depth_target, ray_camera)
        if args.replay_weight:
            loss = loss + args.replay_weight * retained_object_loss(
                pred, parent_prediction, ids < len(parent_names),
            )
        if args.mask_weight:
            mask_target = source_mask.permute(0, 3, 1, 2)
            loss = loss + args.mask_weight * F.binary_cross_entropy_with_logits(mask_logits, mask_target)
            if args.mask_support or args.project_source_color or args.foreground_opacity:
                loss = loss + .5 * args.mask_weight * mask_loss(mask_logits[:, 0].sigmoid(), mask_target[:, 0])
        optim.zero_grad()
        loss.backward()
        optim.step()
        with torch.no_grad():
            for gain, maximum in projection_gains:
                gain.clamp_(0, maximum)
        if args.average_tail and step >= average_start:
            with torch.no_grad():
                if not averages:
                    averages = [parameter.detach().clone() for parameter in trainable]
                else:
                    weight = 1 / (step - average_start + 1)
                    for average, parameter in zip(averages, trainable):
                        average.lerp_(parameter, weight)
        if step%50==0: print(f'step {step} loss {loss.item():.5f}',flush=True)
    if averages:
        with torch.no_grad():
            for parameter, average in zip(trainable, averages):
                parameter.copy_(average)
    pending = directory / 'checkpoint.pending.pt'
    try:
        torch.save(dict(model=model.state_dict(), adapter=adapter, refinement_widths=widths,
                        field_side=field_side, fine_widths=fine_widths, pixel_widths=pixel_widths,
                        mask_blocks=mask_blocks, attention_widths=attention_widths, output_blocks=output_blocks,
                        support_blocks=support_blocks,
                        color_blocks=color_blocks, foreground_blocks=foreground_blocks,
                        monochrome=monochrome, large_refinement=large_refinement,
                        training_objects=names), pending)
        checkpoint_bytes = pending.stat().st_size
        if checkpoint_bytes > model_byte_limit:
            raise ValueError(f'Checkpoint exceeds {model_byte_limit:,} bytes: {checkpoint_bytes:,}')
        pending.replace(directory / 'checkpoint.pt')
    finally:
        pending.unlink(missing_ok=True)
    metrics=evaluate(model,device,directory,source_scale_fraction=args.source_scale_fraction)
    metrics['seen'] = evaluate_seen(model, directory, ROOT / args.source_dataset, images, names, len(parent_names))
    recipe=dict(training_objects=names, validation_objects=[*UNSEEN,'synthetic-tomato'],steps=args.steps,parameter_count=sum(p.numel() for p in model.parameters()),adapter=adapter,source_dataset=str(args.source_dataset), cameras=NOVEL, quality_accepted=args.parent is None, parent=str(args.parent) if args.parent else None,
                monochrome=monochrome, quality_gate='silhouette_iou',
                large_refinement=large_refinement, batch_size=args.batch_size,
                refinement_widths=widths, field_side=field_side, fine_widths=fine_widths, pixel_widths=pixel_widths,
                mask_blocks=mask_blocks, mask_weight=args.mask_weight,
                support_blocks=support_blocks, mask_support=args.mask_support, project_mask_gain=args.mask_support,
                color_blocks=color_blocks, project_source_color=args.project_source_color,
                foreground_blocks=foreground_blocks, foreground_opacity=args.foreground_opacity,
                attention_widths=attention_widths,
                output_blocks=output_blocks, output_side=output_side, input_side=model.input_side,
                training_render_side=render_side,
                interpolate_opacity=args.interpolate_opacity,
                widen_pixel=args.widen_pixel,
                checkpoint_bytes=checkpoint_bytes, model_byte_limit=model_byte_limit,
                render_weight=args.render_weight, source_weight=args.source_weight, field_weight=args.field_weight,
                silhouette_weight=args.silhouette_weight,
                silhouette_area_weight=args.silhouette_area_weight,
                soft_iou_weight=args.soft_iou_weight,
                detach_render_opacity=args.detach_render_opacity,
                ray_profile_weight=args.ray_profile_weight,
                ray_teacher_side=args.ray_teacher_side,
                pool_field_target=args.pool_field_target,
                pool_opacity_fraction=args.pool_opacity_fraction,
                replay_weight=args.replay_weight,
                shape_margin_weight=args.shape_margin_weight,
                pose_probability=args.pose_probability, learning_rate=args.learning_rate, seed=args.seed,
                jittered_pose_probability=args.jittered_pose_probability,
                max_shift_fraction=args.max_shift_fraction,
                source_scale_fraction=args.source_scale_fraction,
                matte_probability=args.matte_probability,
                patterned_background_probability=args.patterned_background_probability,
                color_variant_probability=args.color_variant_probability, color_variant_rows=len(images) - len(names),
                source_degradation_probability=args.source_degradation_probability,
                mirror_probability=args.mirror_probability,
                random_ray_probability=args.random_ray_probability,
                diverse_growth=args.diverse_growth,
                new_pair_probability=args.new_pair_probability, paired_batches=paired_batches,
                parent_pixel_lr_scale=args.parent_pixel_lr_scale,
                new_object_offset=args.new_object_offset, freeze_parent=args.freeze_parent,
                averaged_updates=args.steps - average_start if args.average_tail else 0,
                trainable_parameter_count=sum(parameter.numel() for parameter in trainable))
    if args.parent:
        previous=json.loads((args.parent.parent/'scores.json').read_text())
        recipe['quality_accepted'] = metrics['silhouette_iou'] > previous['silhouette_iou']
        metrics['change_from_parent'] = {key: metrics[key] - previous[key]
                                         for key in ('silhouette_iou', 'foreground_rgb_rmse')
                                         if key in metrics and key in previous}
    (directory/'recipe.json').write_text(json.dumps(recipe,indent=2)); (directory/'scores.json').write_text(json.dumps(metrics,indent=2))
    write_report(directory, metrics)
    write_notebook(directory, recipe, metrics)
    print(json.dumps(dict(recipe=recipe,metrics=metrics),indent=2),flush=True)
if __name__=='__main__': main()
