"""Train experiment 125's convolutional funnels with an 8,192-value latent."""

from importlib import import_module

previous = import_module('000125')
pipeline = previous.pipeline
build_model = previous.build_model

NUMBER = 127
LATENT_DIM = 8192


if __name__ == '__main__':
    pipeline.main(number=NUMBER, dim=LATENT_DIM, model_factory=build_model,
                  encoder_kind='wide_spatial_funnel', host_cache=True)
