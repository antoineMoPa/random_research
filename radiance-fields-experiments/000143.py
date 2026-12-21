"""Overnight experiment 143: Halve latent width to test training efficiency on the strongest comparable recipe (141)."""
from functools import partial
from overnight_models import build_model as build, train
CONFIG = {'volume': True, 'grid16': False, 'chroma': True, 'image_render': True, 'dim': 2048, 'rate': 0.0011}
build_model = partial(build, volume=CONFIG['volume'], grid16=CONFIG['grid16'])

if __name__ == '__main__':
    train(143, parent=125, description='Halve latent width to test training efficiency on the strongest comparable recipe (141)', **CONFIG)
