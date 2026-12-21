"""Experiment 153: 32,768-value latent and native 16³ decoder seed (60% training schedule) from 152."""
from functools import partial
from daytime_variants import build_model as build, train
CONFIG = {'dim': 32768, 'source': 152, 'rate': 0.0011, 'field_steps': 27934, 'image_steps': 18000, 'variant': 'grouped16_seed16', 'image_voxel_supervision': True}
build_model = partial(build, **({'variant': CONFIG['variant']} if 'variant' in CONFIG else {}))

if __name__=='__main__':
    train(153, **CONFIG)
