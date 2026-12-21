"""Experiment 147: Quadruple latent to 8,192; widened from 144."""
from functools import partial
from latent_growth import build_model as build, train
CONFIG = {'dim': 8192, 'source': 144}
build_model = partial(build, **({'variant': CONFIG['variant']} if 'variant' in CONFIG else {}))

if __name__=='__main__':
    train(147, **CONFIG)
