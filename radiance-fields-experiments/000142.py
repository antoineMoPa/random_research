"""Overnight experiment 142: Moderately higher learning rate from sweep 132 on the strongest comparable recipe (141)."""
from functools import partial
from overnight_models import build_model as build, train
CONFIG = {'volume': True, 'grid16': False, 'chroma': True, 'image_render': True, 'dim': 4096, 'rate': 0.002554099295841728}
build_model = partial(build, volume=CONFIG['volume'], grid16=CONFIG['grid16'])

if __name__ == '__main__':
    train(142, parent=125, description='Moderately higher learning rate from sweep 132 on the strongest comparable recipe (141)', **CONFIG)
