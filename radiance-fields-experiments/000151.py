"""Experiment 151: Train image code against actual 3D voxel targets from 150."""
from functools import partial
from daytime_image_teacher import build_model as build, train
CONFIG = {'dim': 8192, 'source': 150, 'rate': 0.00055, 'field_steps': 11639, 'image_steps': 30000}
build_model = partial(build, **({'variant': CONFIG['variant']} if 'variant' in CONFIG else {}))

if __name__=='__main__':
    train(151, **CONFIG)
