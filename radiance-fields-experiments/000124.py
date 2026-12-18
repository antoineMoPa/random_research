"""Train 122's dense autoencoder with Fourier position and depth features."""

from functools import partial
from importlib import import_module
import json
from pathlib import Path

import torch
from torch import nn

pipeline = import_module('000122')
POSITION_FILE = Path(__file__).with_name('position_features_124.json')
POSITION = json.loads(POSITION_FILE.read_text())
SIDE = POSITION['side']
AXIS_CHANNELS = 2 * len(POSITION['periods'])


def axis_features():
    coordinates = torch.arange(SIDE, dtype=torch.float64) + POSITION['offset']
    phases = 2 * torch.pi * coordinates[:, None] / torch.tensor(POSITION['periods'], dtype=torch.float64)
    return torch.stack((phases.sin(), phases.cos()), dim=-1).flatten(1).float()


def plane_features(axis):
    return torch.cat((axis[:, None].expand(-1, SIDE, -1), axis[None].expand(SIDE, -1, -1)), dim=-1)


class PositionedImage(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('positions', plane_features(axis_features()), persistent=False)
        self.mixer = nn.Sequential(nn.Linear(3 + 2 * AXIS_CHANNELS, 16), nn.SiLU(), nn.Linear(16, 3))

    def forward(self, image):
        positions = self.positions.expand(image.shape[0], -1, -1, -1)
        features = self.mixer(torch.cat((image, positions), dim=-1))
        return (image + features).flatten(1)


class FourierEncoders(pipeline.training.LatentFields):
    def __init__(self, config, widths, rgba_width, *, latent_dim):
        super().__init__(config, widths, rgba_width, latent_dim=latent_dim)
        self.image_encoder[0] = PositionedImage()
        axis = axis_features()
        self.register_buffer('depth_basis', axis, persistent=False)
        self.register_buffer('plane_positions', plane_features(axis), persistent=False)
        self.field_position = nn.Sequential(nn.Linear(5 + 3 * AXIS_CHANNELS, 16), nn.SiLU(), nn.Linear(16, 5))

    def projections(self, field):
        # Keep the original RGB, mass, and mean-depth projections.
        base = super().projections(field).view(-1, 3, SIDE, SIDE, 5)
        opacity = field[..., 3]
        # XY, XZ, and YZ each receive opacity-weighted depth coefficients.
        moments = torch.stack([
            opacity.movedim(axis, -1) @ self.depth_basis for axis in (3, 2, 1)
        ], dim=1)
        mass = base[..., 3:4] * 8
        positions = self.plane_positions.expand(base.shape[0], 3, -1, -1, -1)
        features = torch.cat((base, moments / mass.clamp_min(1), positions), dim=-1)
        residual = self.field_position(features) * mass.clamp(0, 1)
        return (base + residual).flatten(1)


build_model = partial(pipeline.build_model, model_type=FourierEncoders)


if __name__ == '__main__':
    pipeline.main(number=124, model_factory=build_model, encoder_kind='fourier_position')
