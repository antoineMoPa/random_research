"""Experiment 150: Independent new channels at 8,192 latent values from 144."""
from functools import partial
from latent_growth import build_model as build, train
CONFIG = {'dim': 8192, 'source': 144, 'rate': 0.0011, 'field_steps': None, 'image_steps': None, 'growth_mode': 'independent'}
build_model = partial(build, **({'variant': CONFIG['variant']} if 'variant' in CONFIG else {}))

if __name__=='__main__':
    train(150, **CONFIG)
