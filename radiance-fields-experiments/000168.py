"""Experiment 168: Repeat the precision-weighted balanced image recipe on the latest voxel decoder (short remaining-budget image continuation)."""
from functools import partial
from daytime_image_teacher import build_model as build, train

CONFIG = {'dim': 32768, 'source': 166, 'variant': 'grouped16_seed16', 'rate': 0.00055, 'image_target_interval': 1, 'image_target_batch': 2, 'image_tversky_fp': 0.58, 'field_tversky_fp': 0.65, 'image_translation_radius': 0, 'image_latent_weight': 1.0, 'field_image_code_mix': 0.25, 'image_target_sampling': 'balanced', 'field_boundary_weight': 0.5, 'field_encoder_frozen': False, 'field_steps': 0, 'image_steps': 15000}
build_model = partial(build, variant=CONFIG['variant'])

if __name__ == '__main__':
    train(168, **CONFIG)
