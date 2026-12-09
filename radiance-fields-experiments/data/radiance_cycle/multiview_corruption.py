"""Augment only the atlas fed to the field decoder, leaving supervision intact."""
import torch


MODES = ('wrong_camera', 'mixed_object', 'noise')


def recipe(percent):
    if not 1 <= percent <= 100:
        raise ValueError('Multiview corruption mix must be between 1 and 100 percent')
    return dict(percent=percent, modes=list(MODES), replaced_views=[1, 2], noise_std=[0.025, 0.12])


def pack_views(views):
    count, _, side, _, channels = views.shape
    return views.reshape(count, 2, 3, side, side, channels).transpose(2, 3).reshape(count, 2 * side, 3 * side, channels)


def corrupt_atlases(atlas, settings, *, generator=None, mode=None):
    count, height, _, channels = atlas.shape
    side = height // 2
    device = atlas.device
    views = atlas.reshape(count, 2, side, 3, side, channels).transpose(2, 3).reshape(count, 6, side, side, channels)
    rows = torch.arange(count, device=device)
    cameras = torch.arange(6, device=device)
    draws = torch.rand(count, 4, device=device, generator=generator)
    kinds = (draws[:, 1] * len(MODES)).long() if mode is None else torch.full_like(rows, MODES.index(mode))
    low, high = settings['replaced_views']
    slots = (draws[:, 2] * (high - low + 1)).long() + low
    rank = torch.rand(count, 6, device=device, generator=generator).argsort(dim=1)
    replace = rank < slots[:, None]
    wrong_camera = (cameras + torch.randint(1, 6, (count, 1), device=device, generator=generator)) % 6
    donor = (rows + torch.randint(1, max(2, count), (count,), device=device, generator=generator)) % count
    low, high = settings['noise_std']
    sigma = (low + (high - low) * draws[:, 3])[:, None, None, None, None]
    noise = torch.randn(views.shape, dtype=views.dtype, device=device, generator=generator)
    noisy = (views + noise * sigma).clamp(0, 1)
    shape = (count, 1, 1, 1, 1)
    changed = torch.where((kinds == 0).reshape(shape), views[rows[:, None], wrong_camera], views[donor])
    changed = torch.where((kinds == 2).reshape(shape), noisy, changed)
    selected = (draws[:, 0] < settings['percent'] / 100).reshape(shape)
    return pack_views(torch.where(selected & replace[:, :, None, None, None], changed, views))
