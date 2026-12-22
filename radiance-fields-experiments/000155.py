"""Experiment 155: Increase direct image-to-voxel supervision frequency from 154."""
from functools import partial
from daytime_image_teacher import build_model as build, train

CONFIG = dict(dim=32768, source=154, rate=0.00055, field_steps=11639,
              image_steps=15000, variant='grouped16_seed16', image_target_interval=2)
build_model = partial(build, variant=CONFIG['variant'])

if __name__ == '__main__':
    train(155, **CONFIG)
