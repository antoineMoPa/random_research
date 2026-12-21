"""Overnight experiment 140: Combine 138 native 3D decoder with 137 color supervision."""
from functools import partial
from overnight_models import build_model as build, train
CONFIG = {'volume': True, 'grid16': False, 'chroma': True, 'image_render': False, 'dim': 4096, 'rate': 0.0011}
build_model = partial(build, volume=CONFIG['volume'], grid16=CONFIG['grid16'])

if __name__ == '__main__':
    train(140, parent=125, description='Combine 138 native 3D decoder with 137 color supervision', **CONFIG)
