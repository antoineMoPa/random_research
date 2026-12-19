"""Keep 128's 16³ features through the latent projection, skipping the 8³ stage."""
from functools import partial
from importlib import import_module

import torch
from torch import nn

baseline = import_module('000128')
funnel = import_module('000125')
pipeline = baseline.pipeline
DIM = baseline.previous.LATENT_DIM


class ChannelGroups(nn.Linear):
    """Four independent global projections, each reading four full 16³ channels."""
    def forward(self, value):
        inputs = value.reshape(-1, 4, self.in_features).transpose(0, 1)
        weights = self.weight.view(4, -1, self.in_features)
        projected = torch.bmm(inputs, weights.transpose(1, 2))
        return projected.transpose(0, 1).flatten(1) + self.bias.to(projected.dtype)


def keep_grid(model):
    model.field_stem = nn.Sequential(*list(model.field_stem.children())[:7], nn.Flatten())
    # Preserve the initialized weights and parameter count of 128's dense layer.
    original = model.field_encoder[0]
    grouped = ChannelGroups(4 * 16**3, original.out_features, device='meta')
    grouped.weight, grouped.bias = original.weight, original.bias
    model.field_encoder[0] = grouped


class GridEncoder(funnel.WideSpatialEncoders):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        keep_grid(self)


build_model = partial(pipeline.build_model, model_type=GridEncoder)
GRID = 'The voxel encoder keeps 16³ resolution. Four groups of four channels each project the entire grid to 2,048 code values. '
LOSS = 'Uses 128’s chroma and neighboring RGB gradient losses, with visible color supervision every eighth image step.'


def train(number, factory, kind, description, field_loss=baseline.voxel_color_loss,
          image_loss=baseline.image_color_loss):
    pipeline.main(number=number, dim=DIM, model_factory=factory, encoder_kind=kind,
                  host_cache=True, extra_field_loss=field_loss, extra_image_loss=image_loss,
                  color_supervision=description)


if __name__ == '__main__':
    train(129, build_model, 'grid16_grouped', GRID + LOSS)
