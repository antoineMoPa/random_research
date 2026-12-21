"""Overnight experiment 137: Color and spatial RGB-gradient supervision from 128."""
from functools import partial
from overnight_models import build_model as build, train
CONFIG = {'volume': False, 'grid16': False, 'chroma': True, 'image_render': False, 'dim': 4096, 'rate': 0.0011}
build_model = partial(build, volume=CONFIG['volume'], grid16=CONFIG['grid16'])

if __name__ == '__main__':
    train(137, parent=125, description='Color and spatial RGB-gradient supervision from 128', **CONFIG)
