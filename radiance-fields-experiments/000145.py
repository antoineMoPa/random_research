"""Overnight experiment 145: Half training budget to measure quality versus runtime on the strongest comparable recipe (143)."""
from functools import partial
from overnight_models import build_model as build, train
CONFIG = {'volume': True, 'grid16': False, 'chroma': True, 'image_render': True, 'dim': 2048, 'rate': 0.0011, 'field_steps': 23278, 'image_steps': 15000}
build_model = partial(build, volume=CONFIG['volume'], grid16=CONFIG['grid16'])

if __name__ == '__main__':
    train(145, parent=125, description='Half training budget to measure quality versus runtime on the strongest comparable recipe (143)', **CONFIG)
