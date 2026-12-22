"""Experiment 163: Structured image-code decoder adaptation with frozen voxel encoder."""
from functools import partial
from daytime_image_teacher import build_model as build, train

CONFIG = {'dim': 32768, 'source': 162, 'variant': 'grouped16_seed16', 'rate': 0.00055, 'image_target_interval': 2, 'image_target_batch': 2, 'image_tversky_fp': None, 'field_tversky_fp': 0.65, 'image_translation_radius': 0, 'image_latent_weight': 1.0, 'field_image_code_mix': 0.25, 'image_target_sampling': 'uniform', 'field_boundary_weight': 0.0, 'field_steps': 11639, 'image_steps': 15000, 'field_encoder_frozen': True}
build_model = partial(build, variant=CONFIG['variant'])

if __name__ == '__main__':
    train(163, **CONFIG)
