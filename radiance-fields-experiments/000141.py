"""Overnight experiment 141: Direct image-space geometry and color supervision on the strongest comparable recipe (140)."""
from functools import partial
from overnight_models import build_model as build, train
CONFIG = {'volume': True, 'grid16': False, 'chroma': True, 'image_render': True, 'dim': 4096, 'rate': 0.0011}
build_model = partial(build, volume=CONFIG['volume'], grid16=CONFIG['grid16'])

if __name__ == '__main__':
    train(141, parent=125, description='Direct image-space geometry and color supervision on the strongest comparable recipe (140)', **CONFIG)
