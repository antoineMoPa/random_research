"""Overnight experiment 144: Retain 16³ voxel features on the best decoder configuration on the strongest comparable recipe (143)."""
from functools import partial
from overnight_models import build_model as build, train
CONFIG = {'volume': True, 'grid16': True, 'chroma': True, 'image_render': True, 'dim': 2048, 'rate': 0.0011}
build_model = partial(build, volume=CONFIG['volume'], grid16=CONFIG['grid16'])

if __name__ == '__main__':
    train(144, parent=125, description='Retain 16³ voxel features on the best decoder configuration on the strongest comparable recipe (143)', **CONFIG)
