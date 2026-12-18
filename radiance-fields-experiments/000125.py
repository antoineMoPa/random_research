"""Train 123's image and voxel pipeline with 16,384-feature convolutional funnels."""

from functools import partial
from importlib import import_module

from torch import nn

previous = import_module('000123')
pipeline = previous.pipeline

NUMBER = 125
WIDTH = 16_384


class PlaneLayout(nn.Module):
    def forward(self, value):
        batch = value.shape[0]
        return value.reshape(batch, 3, 8, 64, 64).permute(0, 1, 3, 4, 2).reshape(batch, -1)


class WideSpatialEncoders(previous.SpatialEncoders):
    def __init__(self, config, widths, rgba_width, *, latent_dim):
        super().__init__(config, widths, rgba_width, latent_dim=latent_dim)
        self.image_encoder = nn.Sequential(
            nn.Sequential(
                previous.AddCoordinates(2),                         # 5 × 64²
                nn.Conv2d(5, 16, 3, padding=1),                      # 16 × 64²
                nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1),            # 32 × 32²
                nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1),            # 64 × 16²
                nn.ReLU(),
                nn.Flatten(),                                      # 16,384
            ),
            nn.Linear(WIDTH, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.field_stem = nn.Sequential(
            previous.AddCoordinates(3),                             # 7 × 64³
            nn.Conv3d(7, 8, 3, padding=1),                           # 8 × 64³
            nn.ReLU(),
            nn.Conv3d(8, 8, 3, stride=2, padding=1),                 # 8 × 32³
            nn.ReLU(),
            nn.Conv3d(8, 16, 3, stride=2, padding=1),                # 16 × 16³
            nn.ReLU(),
            nn.Conv3d(16, 32, 3, stride=2, padding=1),               # 32 × 8³
            nn.ReLU(),
            nn.Flatten(),                                           # 16,384
        )
        self.field_encoder = nn.Sequential(
            nn.Linear(WIDTH, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        # Expand the latent straight to 16,384 and grow the representation into
        # the same three feature planes expected by 123's per-voxel RGBA head.
        self.planes = nn.Sequential(
            nn.Linear(latent_dim, WIDTH),
            nn.ReLU(),
            nn.Unflatten(1, (64, 16, 16)),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1),                         # 32 × 32²
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(32, 24, 3, padding=1),                         # 24 × 64²
            PlaneLayout(),                                          # 3 × 64² × 8
        )


build_model = partial(pipeline.build_model, model_type=WideSpatialEncoders)


if __name__ == '__main__':
    pipeline.main(number=NUMBER, model_factory=build_model, encoder_kind='wide_spatial_funnel')
