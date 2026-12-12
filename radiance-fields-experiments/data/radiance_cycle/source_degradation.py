"""Source-only image degradations for supervised image-to-field training."""
import math

import torch
from torch.nn import functional as F

from .image_pose import translate


MODES = ('overlay', 'white_noise', 'rough_edge', 'occlusion', 'blur', 'compression', 'overlay_noise')
RECIPE = dict(version=1, seed=66026, evaluation_seed=66027, clean_probability=0.5,
              clean_predicted_views_probability=0.25, overlay_opacity=0.10,
              overlay_max_shift=0.15, noise_std=[0.02, 0.08], occlusion_size=[0.15, 0.32],
              blur_strength=[0.45, 0.95], compression_step=[0.008, 0.035],
              quantization_levels=[24, 64], modes=list(MODES))


def compression_artifacts(images, strength, levels):
    """Approximate block compression with 8×8 DCT quantization and reduced color levels."""
    _, height, width, _ = images.shape
    pixels = F.pad(images.permute(0, 3, 1, 2), (0, -width % 8, 0, -height % 8), mode='replicate')
    blocks = pixels.unfold(2, 8, 8).unfold(3, 8, 8)
    frequencies = torch.arange(8, device=images.device, dtype=images.dtype)
    basis = math.sqrt(2 / 8) * (math.pi / 8 * frequencies[:, None] * (frequencies + 0.5)).cos()
    basis[0] /= math.sqrt(2)
    spectrum = basis @ (blocks - 0.5) @ basis.T
    weights = 1 + (frequencies[:, None] + frequencies) / 4
    step = strength[:, None, None, None, None, None] * weights
    decoded = basis.T @ (step * (spectrum / step).round()) @ basis + 0.5
    decoded = decoded.transpose(3, 4).reshape_as(pixels).permute(0, 2, 3, 1)[:, :height, :width]
    levels = levels[:, None, None, None]
    return (decoded * levels).round() / levels


@torch.no_grad()
def degrade_sources(images, alpha, donors, donor_weights, generator, *, recipe=RECIPE, mode=None):
    count, height, width, _ = images.shape
    device = images.device
    shape = (count, 1, 1, 1)
    draws = torch.rand(count, 13, device=device, generator=generator)
    if mode is None:
        modes = (draws[:, 1] * len(MODES)).long()
        modes = torch.where(draws[:, 0] < recipe['clean_probability'], -1, modes)
    else:
        modes = torch.full((count,), MODES.index(mode), device=device)

    def between(name, index):
        low, high = recipe[name]
        return low + (high - low) * draws[:, index]

    ids = torch.multinomial(donor_weights, 1, generator=generator).squeeze(1)
    selected_donors = donors(ids) if callable(donors) else donors[ids]
    shifted = translate(selected_donors, (2 * draws[:, 2:4] - 1) * recipe['overlay_max_shift'])
    opacity = recipe['overlay_opacity']
    overlay = images * (1 - opacity * shifted[..., 3:]) + opacity * shifted[..., :3]
    noise = torch.randn(images.shape, device=device, dtype=images.dtype, generator=generator)
    noise *= between('noise_std', 4).reshape(shape)

    mask = alpha.permute(0, 3, 1, 2)
    edge = F.max_pool2d(mask, 3, 1, 1) - (-F.max_pool2d(-mask, 3, 1, 1))
    edge = edge.permute(0, 2, 3, 1)
    jitter = torch.rand(alpha.shape, device=device, generator=generator)
    matte = draws[:, 5].reshape(shape)
    rough_edge = torch.lerp(images, matte, 0.7 * edge * (jitter < 0.5))

    x = (torch.arange(width, device=device) + 0.5) / width
    y = (torch.arange(height, device=device) + 0.5) / height
    centers = 0.32 + 0.36 * draws[:, 6:8]
    size = between('occlusion_size', 8) / 2
    covered = ((x - centers[:, 0, None]).abs() < size[:, None])[:, None, :]
    covered = covered & ((y - centers[:, 1, None]).abs() < size[:, None])[:, :, None]
    occluded = torch.where(covered[..., None], draws[:, None, None, 9:12], images)

    blurred = F.avg_pool2d(images.permute(0, 3, 1, 2), 3, 1, 1, count_include_pad=False).permute(0, 2, 3, 1)
    blurred = torch.lerp(images, blurred, between('blur_strength', 12).reshape(shape))
    compressed = compression_artifacts(images, between('compression_step', 5), between('quantization_levels', 12).round())
    variants = (overlay, images + noise, rough_edge, occluded, blurred, compressed, overlay + noise)
    result = images
    for index, degraded in enumerate(variants):
        result = torch.where((modes == index).reshape(shape), degraded.clamp(0, 1), result)
    predicted = (modes >= 0) | (draws[:, 1] < recipe['clean_predicted_views_probability'])
    return result, predicted
