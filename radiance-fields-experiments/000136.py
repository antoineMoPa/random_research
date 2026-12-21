"""Widen 135's three dense hidden layers while retaining its 8,192-value latent."""
from functools import partial
from importlib import import_module

pipeline = import_module('000122')
LATENT_DIM = 8192
WIDTHS = (1536, 1536, 1536)  # voxel encoder, plane decoder, image encoder


class WideDense(pipeline.training.LatentFields):
    def __init__(self, config, widths, rgba_width, *, latent_dim):
        super().__init__(config, WIDTHS, rgba_width, latent_dim=latent_dim)


build_model = partial(pipeline.build_model, model_type=WideDense)


if __name__ == '__main__':
    pipeline.main(number=136, dim=LATENT_DIM, model_factory=build_model, host_cache=True)
