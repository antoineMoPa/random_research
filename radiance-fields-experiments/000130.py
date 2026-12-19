"""Isolate the color decoder change with 128's original voxel and image encoders."""
from functools import partial
from importlib import import_module

import torch
from torch import nn

grid = import_module('000129')


class ColorDecoder(grid.funnel.WideSpatialEncoders):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Keep the original opacity row, including its negative bias.
        original = self.rgba[2]
        self.rgba[2] = nn.Linear(original.in_features, 1)
        with torch.no_grad():
            self.rgba[2].weight.copy_(original.weight[3:])
            self.rgba[2].bias.copy_(original.bias[3:])
        self.color_planes = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 24, 4, stride=2, padding=1),
            grid.funnel.PlaneLayout(),
        )
        self.rgb = nn.Sequential(nn.Linear(8, 48), nn.ReLU(), nn.Linear(48, 3))

    @staticmethod
    def features(planes):
        xy, xz, yz = planes.view(-1, 3, 64, 64, 8).unbind(1)
        return xy[:, :, :, None] + xz[:, :, None, :] + yz[:, None, :, :]

    def decode(self, code):
        shared = self.planes[:3](code)  # 64 × 16²
        alpha = self.rgba(self.features(self.planes[3:](shared)))
        rgb = self.rgb(self.features(self.color_planes(shared)))
        return torch.cat((rgb, alpha), dim=-1).float().sigmoid()


build_model = partial(grid.pipeline.build_model, model_type=ColorDecoder)
COLOR = ('From the shared 16² decoder grid, opacity uses 128’s bilinear path. '
         'RGB uses separate learned transposed convolutions, planes and a per-voxel head. ')


if __name__ == '__main__':
    grid.train(130, build_model, 'grid8_split_color', COLOR + grid.LOSS)
