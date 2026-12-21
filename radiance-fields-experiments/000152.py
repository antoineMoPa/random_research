"""Experiment 152: 16,384-value global latent using eight channel groups from 151."""
from functools import partial
from daytime_variants import build_model as build, train
CONFIG = {'dim': 16384, 'source': 151, 'rate': 0.0011, 'field_steps': None, 'image_steps': None, 'variant': 'grouped8', 'image_voxel_supervision': True}
build_model = partial(build, **({'variant': CONFIG['variant']} if 'variant' in CONFIG else {}))

if __name__=='__main__':
    train(152, **CONFIG)
