"""125-based controlled variations for the overnight investigation."""
from functools import partial
from importlib import import_module

import torch
from torch import nn

base = import_module('000125')
grid = import_module('000129')
color = import_module('000128')
pipeline = base.pipeline


class Volumetric(base.WideSpatialEncoders):
    """Decode the common code into a native XYZ feature grid."""
    def __init__(self, *args, latent_dim, **kwargs):
        super().__init__(*args, latent_dim=latent_dim, **kwargs)
        self.planes = nn.Sequential(
            nn.Linear(latent_dim, 32 * 8**3), nn.ReLU(),
            nn.Unflatten(1, (32, 8, 8, 8)),
            nn.ConvTranspose3d(32, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose3d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose3d(16, 8, 4, stride=2, padding=1),
        )

    def decode(self, code):
        features = self.planes(code).movedim(1, -1)
        return self.rgba(features).float().sigmoid()


def build_model(dim, *, volume=False, grid16=False):
    model = pipeline.build_model(dim, Volumetric if volume else base.WideSpatialEncoders)
    if grid16:
        grid.keep_grid(model)
    return model


def image_render_loss(model, codes, source, step, *, feedback_source=None):
    """Supervise visible geometry and color through the frozen decoder."""
    if step % 4:
        return None
    source = source[:4]
    feedback_source = source if feedback_source is None else feedback_source[:4]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        field = model.decode_image(codes[:4], feedback_source)
    rgb, opacity = pipeline.render_field(field, *pipeline.ISO, side=64, return_alpha=True)
    mask = ((source - source.new_tensor(pipeline.BACKGROUND)).abs().amax(-1) > .03).float()
    return (.25 * color.weighted_error(rgb-source, mask) +
            .5 * color.color_detail(rgb-source, mask) +
            .2 * nn.functional.binary_cross_entropy(opacity.clamp(1e-6, 1-1e-6), mask))


def train(number, *, parent=125, volume=False, grid16=False, chroma=False,
          image_render=False, dim=4096, rate=.0011, description='', field_steps=None, image_steps=None):
    from latent_report import read
    parent_record = read(pipeline.training.DATA / '117/provenance.json')
    factory = partial(build_model, volume=volume, grid16=grid16)
    pipeline.main(
        number=number, dim=dim, model_factory=factory,
        encoder_kind='overnight_spatial', host_cache=True,
        extra_field_loss=color.voxel_color_loss if chroma else None,
        extra_image_loss=image_render_loss if image_render else color.image_color_loss if chroma else None,
        learning_rate_scale=rate/.0011, color_supervision=description,
        field_steps_override=field_steps, image_steps_override=image_steps,
        record_extra=dict(baseline=parent, prompt_set=parent_record['prompt_set'],
                          architecture=dict(volume=volume, grid16=grid16, chroma=chroma,
                                            image_render=image_render, dim=dim, rate=rate,
                                            field_steps=field_steps, image_steps=image_steps)),
    )
