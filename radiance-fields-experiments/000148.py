"""Experiment 148: Equal-training continuation control at 2,048."""
from functools import partial
from latent_growth import build_model as build, train
CONFIG = {'dim': 2048, 'source': 144}
build_model = partial(build, **({'variant': CONFIG['variant']} if 'variant' in CONFIG else {}))

if __name__=='__main__':
    train(148, **CONFIG)
