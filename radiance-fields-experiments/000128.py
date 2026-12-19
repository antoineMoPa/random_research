"""Train 127's architecture with additional chroma and local color supervision."""

from importlib import import_module

import torch

previous = import_module('000127')
pipeline = previous.pipeline

NUMBER = 128
CHROMA_WEIGHT = 1.0
GRADIENT_WEIGHT = 0.5
IMAGE_COLOR_INTERVAL = 8
IMAGE_COLOR_BATCH = 4


def weighted_error(residual, opacity):
    return (residual.abs().mean(-1) * opacity).sum() / opacity.sum().clamp_min(1)


def color_detail(residual, opacity):
    # Signed channel deviations preserve hue and saturation separately from luminance.
    chroma = residual - residual.mean(-1, keepdim=True)
    chroma_error = weighted_error(chroma, opacity)

    # Match RGB changes only across adjacent occupied cells or visible pixels.
    gradients = []
    for axis in range(1, opacity.ndim):
        span = opacity.shape[axis] - 1
        adjacent = torch.minimum(opacity.narrow(axis, 0, span), opacity.narrow(axis, 1, span))
        gradients.append(weighted_error(torch.diff(residual, dim=axis), adjacent))
    gradient_error = torch.stack(gradients).mean()
    return CHROMA_WEIGHT * chroma_error + GRADIENT_WEIGHT * gradient_error


def voxel_color_loss(decoded, target):
    # Use target opacity so the model cannot hide color errors by reducing opacity.
    return color_detail(decoded[..., :3] - target[..., :3], target[..., 3])


def image_color_loss(model, codes, source, step, *, extra_detail=None):
    if step % IMAGE_COLOR_INTERVAL:
        return None
    source = source[:IMAGE_COLOR_BATCH]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        decoded = model.decode(codes[:IMAGE_COLOR_BATCH])
    rendered = pipeline.render_field(decoded, *pipeline.ISO, side=64)
    foreground = ((source - source.new_tensor(pipeline.BACKGROUND)).abs().amax(-1) > .03).float()
    residual = rendered - source
    loss = .25 * weighted_error(residual, foreground) + .5 * color_detail(residual, foreground)
    return loss if extra_detail is None else loss + .25 * extra_detail(residual, foreground)


if __name__ == '__main__':
    pipeline.main(
        number=NUMBER, dim=previous.LATENT_DIM, model_factory=previous.build_model,
        encoder_kind='wide_spatial_funnel', host_cache=True,
        extra_field_loss=voxel_color_loss, extra_image_loss=image_color_loss,
        color_supervision=('127’s geometry losses plus target-opacity-weighted chroma (1×) and '
                           'adjacent-voxel RGB gradients (0.5×). Every eighth image step also supervises '
                           'visible RGB, chroma and local color contrast through the frozen decoder.'),
    )
