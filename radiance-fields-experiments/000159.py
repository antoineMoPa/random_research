"""Experiment 159: Intermediate image Tversky false-positive weight with balanced targets."""
from functools import partial
from daytime_image_teacher import build_model as build, train

CONFIG = {'dim': 32768, 'source': 155, 'variant': 'grouped16_seed16', 'rate': 0.00055, 'image_target_interval': 1, 'image_target_batch': 2, 'image_tversky_fp': 0.58, 'field_tversky_fp': None, 'image_translation_radius': 0, 'image_latent_weight': 1.0, 'field_image_code_mix': 0.0, 'field_steps': 0, 'image_steps': 30000, 'image_target_sampling': 'balanced'}
build_model = partial(build, variant=CONFIG['variant'])

if __name__ == '__main__':
    train(159, **CONFIG)
