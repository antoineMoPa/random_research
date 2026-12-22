"""Experiment 156: Frozen voxel path; supervise image voxels every step."""
from functools import partial
from daytime_image_teacher import build_model as build, train

CONFIG = {'dim': 32768, 'source': 155, 'variant': 'grouped16_seed16', 'rate': 0.00055, 'image_target_interval': 1, 'image_target_batch': 2, 'image_tversky_fp': None, 'field_tversky_fp': None, 'image_translation_radius': 0, 'image_latent_weight': 1.0, 'field_steps': 0, 'image_steps': 30000}
build_model = partial(build, variant=CONFIG['variant'])

if __name__ == '__main__':
    train(156, **CONFIG)
