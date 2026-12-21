"""Overnight experiment 139: Retain voxel encoder features at 16³."""
from functools import partial
from overnight_models import build_model as build, train
CONFIG = {'volume': False, 'grid16': True, 'chroma': False, 'image_render': False, 'dim': 4096, 'rate': 0.0011}
build_model = partial(build, volume=CONFIG['volume'], grid16=CONFIG['grid16'])

if __name__ == '__main__':
    train(139, parent=125, description='Retain voxel encoder features at 16³', **CONFIG)
