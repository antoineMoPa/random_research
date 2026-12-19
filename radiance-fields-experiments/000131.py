"""Combine the 16³ encoder and separate RGB decoder with multiscale RGB differences."""
from functools import partial
from importlib import import_module

import torch

color = import_module('000130')
grid = color.grid
baseline = grid.baseline


class GridColorDecoder(color.ColorDecoder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        grid.keep_grid(self)


build_model = partial(grid.pipeline.build_model, model_type=GridColorDecoder)


def multiscale(residual, opacity):
    # Distance 1 is already supervised by 128. Compare endpoints at longer
    # distances on the native grid, without pooling either RGB or geometry.
    losses = []
    for distance in (2, 4, 8):
        for axis in range(1, opacity.ndim):
            length = opacity.size(axis) - distance
            weight = torch.minimum(opacity.narrow(axis, 0, length), opacity.narrow(axis, distance, length))
            delta = residual.narrow(axis, distance, length) - residual.narrow(axis, 0, length)
            losses.append(baseline.weighted_error(delta, weight))
    return torch.stack(losses).mean()


def voxel_loss(decoded, target):
    residual = decoded[..., :3] - target[..., :3]
    return baseline.voxel_color_loss(decoded, target) + .5 * multiscale(residual, target[..., 3])


def image_loss(model, codes, source, step):
    return baseline.image_color_loss(model, codes, source, step, extra_detail=multiscale)


if __name__ == '__main__':
    grid.train(131, build_model, 'grid16_grouped_split_color', grid.GRID + color.COLOR + grid.LOSS +
               ' Adds RGB difference errors at offsets 2, 4 and 8 on the original grid '
               '(0.5× for voxels, 0.25× for visible pixels).', voxel_loss, image_loss)
