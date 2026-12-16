"""Repeat 120 from scratch with a 4,096-value voxel latent."""
from importlib import import_module

if __name__ == '__main__':
    import_module('000120').main(number=121, baseline_number=120, latent_dim=4096)
