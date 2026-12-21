"""Experiment 154: Lower-LR continuation of the 32,768-value native 16³ decoder from 153."""
from functools import partial
from daytime_image_teacher import build_model as build, train
CONFIG = {'dim': 32768, 'source': 153, 'rate': 0.00055, 'field_steps': 11639, 'image_steps': 15000, 'variant': 'grouped16_seed16'}
build_model = partial(build, **({'variant': CONFIG['variant']} if 'variant' in CONFIG else {}))

if __name__=='__main__':
    train(154, **CONFIG)
