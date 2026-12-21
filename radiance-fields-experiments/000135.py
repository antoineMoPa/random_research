"""Repeat 122 from scratch with an 8,192-value latent."""
from importlib import import_module

pipeline = import_module('000122')
build_model = pipeline.build_model
LATENT_DIM = 8192

if __name__ == '__main__':
    pipeline.main(number=135, dim=LATENT_DIM, model_factory=build_model)
