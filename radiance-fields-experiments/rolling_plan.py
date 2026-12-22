"""Multiview, denoising and source feedback hypotheses for the rolling runner."""
TRIALS = [
    ('Three orthogonal novel-view losses after latent decoding', dict(field_steps=0, image_steps=15000, image_multiview_weight=.25, image_latent_noise=0.0)),
    ('Gaussian latent perturbation for robust decoded opacity', dict(field_steps=0, image_steps=15000, image_multiview_weight=0.0, image_latent_noise=.05)),
    ('Stronger multiview supervision after the latent', dict(field_steps=0, image_steps=15000, image_multiview_weight=.5, image_latent_noise=0.0)),
    ('Joint low-noise latent denoising and multiview supervision', dict(field_steps=0, image_steps=15000, image_multiview_weight=.25, image_latent_noise=.05)),
    ('Higher visible-source reconstruction feedback with multiview supervision', dict(field_steps=0, image_steps=15000, image_render_weight=2.0, image_multiview_weight=.25, image_latent_noise=0.0)),
    ('Moderate Gaussian perturbations for image latents', dict(field_steps=0, image_steps=15000, image_multiview_weight=0.0, image_latent_noise=.1)),
    ('Reduced latent regression weight with multiview and direct voxel supervision', dict(field_steps=0, image_steps=15000, image_multiview_weight=.25, image_latent_weight=.5, image_latent_noise=0.0)),
    ('Decoder adaptation to image codes before multiview retraining', dict(field_steps=6000, image_steps=15000, field_encoder_frozen=True, field_image_code_mix=.5, image_multiview_weight=.25, image_latent_noise=0.0)),
]
