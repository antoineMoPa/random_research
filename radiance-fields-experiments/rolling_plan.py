"""Shape correctness, full rotation and unknown-image robustness experiments."""
import json
from pathlib import Path

baseline_variant = json.loads((Path(__file__).parent/'data/baseline/provenance.json').read_text())['architecture']['variant']


def extend(suffix):
    return baseline_variant if suffix in baseline_variant else baseline_variant + suffix


TRIALS = [
    ('Train with varied noisy backgrounds while preserving the foreground', dict(field_steps=0, image_steps=15000, image_background_noise_probability=.5, image_background_noise_strength=.1, image_multiview_weight=0.0, image_latent_noise=0.0)),
    ('Target-conditioned symmetry loss for image-to-voxel shape', dict(field_steps=0, image_steps=15000, image_symmetry_weight=.35, image_multiview_weight=0.0, image_latent_noise=0.0)),
    ('Generate all six orthogonal faces before latent projection', dict(field_steps=0, image_steps=15000, variant=extend('_sixviews'), image_pre_view_weight=.5, image_multiview_weight=0.0, image_latent_noise=0.0)),
    ('Stronger target-conditioned occupancy symmetry on robust inputs', dict(field_steps=0, image_steps=15000, image_symmetry_weight=1.0, image_multiview_weight=0.0, image_latent_noise=0.0)),
    ('Randomized full-orbit silhouette overlap and symmetry supervision', dict(field_steps=0, image_steps=15000, image_orbit_weight=.15, image_symmetry_weight=.35, image_tversky_fp=.5, image_multiview_weight=0.0, image_latent_noise=0.0)),
    ('Lift generated pre-latent orthogonal views into decoded voxels for shape feedback', dict(field_steps=0, image_steps=12000, variant=extend('_previewvoxel'), image_pre_view_weight=.5, image_orbit_weight=.1, image_symmetry_weight=.35, image_multiview_weight=0.0, image_latent_noise=0.0)),
    ('Supervise projected depth from random camera angles to preserve visible and hidden surface placement', dict(field_steps=0, image_steps=12000, image_depth_weight=.3, image_orbit_weight=.15, image_symmetry_weight=.35, image_tversky_fp=.5, image_multiview_weight=0.0, image_latent_noise=0.0)),
    ('Prioritize full-orbit shape overlap over latent regression', dict(field_steps=0, image_steps=10000, image_orbit_weight=.3, image_symmetry_weight=.35, image_tversky_fp=.5, image_latent_weight=.5, image_multiview_weight=0.0, image_latent_noise=0.0)),
    ('Include white, solid color and smooth cluttered backgrounds during training', dict(field_steps=0, image_steps=12000, image_background_noise_probability=.5, image_background_noise_diverse=True, image_multiview_weight=0.0, image_latent_noise=0.0)),
    ('Strengthen shape edges and symmetry on all visible and hidden sides', dict(field_steps=0, image_steps=12000, image_boundary_weight=.5, image_symmetry_weight=.5, image_orbit_weight=.1, image_multiview_weight=0.0, image_latent_noise=0.0)),
    ('Increase varied background exposure and preserve target geometry', dict(field_steps=0, image_steps=15000, image_background_noise_probability=.75, image_background_noise_strength=.15, image_orbit_weight=.1, image_symmetry_weight=.35, image_multiview_weight=0.0, image_latent_noise=0.0)),
    ('Adapt voxel decoder to image-code errors with symmetric full-orbit supervision', dict(field_steps=6000, image_steps=12000, field_encoder_frozen=True, field_image_code_mix=.25, image_symmetry_weight=.35, image_orbit_weight=.1, image_multiview_weight=0.0, image_latent_noise=0.0)),
    ('Strengthen six-face generation and directly supervise the decoded geometry', dict(field_steps=0, image_steps=15000, variant=extend('_sixviews'), image_pre_view_weight=1.0, image_symmetry_weight=.35, image_orbit_weight=.15, image_multiview_weight=0.0, image_latent_noise=0.0)),
]
