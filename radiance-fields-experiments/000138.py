"""Overnight experiment 138: Learned native 3D decoder in place of the tri-plane decoder."""
from functools import partial
from overnight_models import build_model as build, train
CONFIG = {'volume': True, 'grid16': False, 'chroma': False, 'image_render': False, 'dim': 4096, 'rate': 0.0011}
build_model = partial(build, volume=CONFIG['volume'], grid16=CONFIG['grid16'])

if __name__ == '__main__':
    train(138, parent=125, description='Learned native 3D decoder in place of the tri-plane decoder', **CONFIG)
