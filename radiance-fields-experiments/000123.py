"""Replace 122's input encoders with overlapping convolutions and coordinates.

Train the voxel autoencoder from scratch, then fit the image encoder against
its frozen codes. Reuse 122's composed-scene dataset, losses, and evaluation.
"""

from importlib import import_module

import torch
from torch import nn

pipeline = import_module('000122')

NUMBER = 123


class AddCoordinates(nn.Module):
    """Append one normalized coordinate channel per spatial axis."""

    def __init__(self, dimensions):
        super().__init__()
        axis = torch.linspace(-1, 1, 64)
        coordinates = torch.stack(torch.meshgrid(*([axis] * dimensions), indexing='ij'), dim=-1)
        self.register_buffer('coordinates', coordinates, persistent=False)

    def forward(self, value):
        coordinates = self.coordinates.to(dtype=value.dtype).expand(value.shape[0], *self.coordinates.shape)
        return torch.cat((value, coordinates), dim=-1).movedim(-1, 1)


class SpatialEncoders(pipeline.training.LatentFields):
    def __init__(self, config, widths, rgba_width, *, latent_dim):
        super().__init__(config, widths, rgba_width, latent_dim=latent_dim)
        self.stages.clear()
        # XY/XYZ axes survive both overlapping convolutions as a feature grid.
        # The flattened grid sizes match 122's dense input widths.
        self.image_encoder[0] = nn.Sequential(
            AddCoordinates(2),                            # 5 × 64 × 64
            nn.Conv2d(5, 16, 3, stride=2, padding=1),      # 16 × 32 × 32
            nn.ReLU(),
            nn.Conv2d(16, 48, 3, stride=2, padding=1),     # 48 × 16 × 16
            nn.ReLU(),
            nn.Flatten(),                                 # 12,288 values
        )
        self.field_stem = nn.Sequential(
            AddCoordinates(3),                            # 7 × 64³
            nn.Conv3d(7, 8, 3, stride=2, padding=1),       # 8 × 32³
            nn.ReLU(),
            nn.Conv3d(8, 15, 3, stride=2, padding=1),      # 15 × 16³
            nn.ReLU(),
            nn.Flatten(),                                 # 61,440 values
        )

    def encode(self, field):
        return self.field_encoder(self.field_stem(field))


def build_model(dim):
    training = pipeline.training
    architecture = training.read(training.DATA / '117/provenance.json')['config']
    config = dict(training.read(training.PARENT / 'provenance.json')['config'], width=architecture['width'])
    return SpatialEncoders(training.Config.from_dict(config), architecture['latent_widths'],
                           architecture['rgba_width'], latent_dim=dim)


if __name__ == '__main__':
    pipeline.main(number=NUMBER, model_factory=build_model, spatial_encoders=True)
