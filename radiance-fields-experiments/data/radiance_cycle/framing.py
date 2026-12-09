"""Change source framing while the image path learns the original object."""
import torch
from torch.nn.functional import affine_grid, grid_sample

from .backgrounds import training_images
from .core import ISO
from .deformation import on_background, teacher_rgba

RECIPE = dict(version=1, seed=57126, evaluation_seed=57127, every_steps=4,
              scale=[0.9, 1.1], fov_degrees=[36.0, 44.0])
CONDITIONS = ('scale', 'fov', 'scale_fov')


def draw_framing(count, generator, *, recipe=RECIPE):
    draw = torch.rand(count, 2, generator=generator, device=generator.device)
    limits = draw.new_tensor((recipe['scale'], recipe['fov_degrees']))
    return (limits[:, 0] + draw * (limits[:, 1] - limits[:, 0])).unbind(1)


def scale_source(rgba, scales):
    images = rgba.permute(0, 3, 1, 2)
    matrices = rgba.new_zeros(len(images), 2, 3)
    matrices[:, 0, 0] = matrices[:, 1, 1] = 1 / scales
    grid = affine_grid(matrices, images.shape, align_corners=False)
    return grid_sample(images, grid, align_corners=False).permute(0, 2, 3, 1)


@torch.no_grad()
def framed_training_images(data, step, *, return_alpha=False):
    fields = data['field']
    recipe = data['framing_recipe']
    condition = CONDITIONS[(step // recipe['every_steps'] - 1) % len(CONDITIONS)]
    generator = torch.Generator(device=fields.device).manual_seed(recipe['seed'] + step)
    scales, fovs = draw_framing(len(fields), generator, recipe=recipe)
    side = data['image'].shape[1]
    sources = []
    for block, lenses in zip(fields.split(8), fovs.split(8)):
        sources.append(teacher_rgba(block, ISO, side, fov=None if condition == 'scale' else lenses))
    source = torch.cat(sources)
    if condition != 'fov':
        source = scale_source(source, scales)
    alpha = source[..., 3:]
    images = training_images(on_background(source), 1 - alpha, step, recipe=data['background_recipe'])
    return (images, alpha) if return_alpha else images
