"""Perturb source camera angles and image position for image-to-3D training."""
from pathlib import Path
from tempfile import TemporaryDirectory
from decimal import Decimal, ROUND_HALF_UP

import torch
from torch.nn.functional import affine_grid, grid_sample

from .backgrounds import RECIPE as BACKGROUND_RECIPE, source_objects, training_images
from .core import BACKGROUND, FACES, ISO

RECIPE = dict(version=1, max_shift_fraction=0.05, max_angle_degrees=18,
              perturbed_views_per_object=8, canonical_probability=0.25,
              render_seed=45126, sampling_seed=45127, evaluation_seed=45128)
EXPANDED_RECIPE = dict(RECIPE, version=2, max_shift_fraction=0.0575, max_angle_degrees=20.7,
                       perturbed_views_per_object=10, extra_pose_seed=47126)
MATCHED_TARGETS = dict(version=1, orientation='input_camera_relative_to_canonical',
                       translation='canonical', field_interpolation='premultiplied_trilinear',
                       canonical_probability=0)


def angle_growth_recipe(round_number):
    views = EXPANDED_RECIPE['perturbed_views_per_object']
    factor = Decimal('1.1')
    for _ in range(round_number):
        views = int((views * factor).to_integral_value(rounding=ROUND_HALF_UP))
    limit = Decimal(str(EXPANDED_RECIPE['max_angle_degrees'])) * factor ** round_number
    return dict(EXPANDED_RECIPE, version=3, angle_growth_round=round_number,
                perturbed_views_per_object=views, max_angle_degrees=float(limit))


def _bounded_angles(limit):
    lower = torch.tensor([min(limit, 180), min(limit, 90 + ISO[1]), min(limit, 180)])
    upper = torch.tensor([min(limit, 180), min(limit, 90 - ISO[1]), min(limit, 180)])
    return lower, upper


def render_source(obj, side, angles):
    """Return premultiplied RGB and alpha for yaw, pitch and roll deltas."""
    from .mesh import render_mesh

    yaw, pitch, roll = angles
    rgba = torch.from_numpy(render_mesh(obj, ISO[0] + yaw, ISO[1] + pitch, side, roll=roll))
    rgba[..., :3] *= rgba[..., 3:]
    return rgba


def translate(rgba, shifts):
    """Translate by signed fractions of the width and height, using transparent padding."""
    images = rgba.permute(0, 3, 1, 2)
    matrices = rgba.new_zeros(len(rgba), 2, 3)
    matrices[:, 0, 0] = matrices[:, 1, 1] = 1
    matrices[:, :, 2] = -2 * shifts
    grid = affine_grid(matrices, images.shape, align_corners=False)
    return grid_sample(images, grid, align_corners=False).permute(0, 2, 3, 1)


def pose_angles(count, recipe=RECIPE):
    if 'angle_growth_round' in recipe:
        bank = [pose_angles(count, EXPANDED_RECIPE)]
        previous = EXPANDED_RECIPE
        for step in range(1, recipe['angle_growth_round'] + 1):
            current = angle_growth_recipe(step)
            start = previous['perturbed_views_per_object']
            size = current['perturbed_views_per_object'] - start
            low, high = _bounded_angles(current['max_angle_degrees'])
            prior_low, prior_high = _bounded_angles(previous['max_angle_degrees'])
            generator = torch.Generator().manual_seed(RECIPE['render_seed'] + 100_000 + step)
            draws = torch.rand(count, size, 3, generator=generator) * 2 - 1
            negative = draws < 0
            limits = torch.where(negative, low, high)
            inner = torch.where(negative, prior_low, prior_high)
            axis = (torch.arange(count)[:, None] + torch.arange(start, start + size)) % 3
            axis = axis[..., None]
            angles = draws * limits
            boundary = draws.sign() * (inner + draws.abs() * (limits - inner))
            wider = torch.where(limits > inner, boundary, angles)
            bank.append(angles.scatter(2, axis, wider.gather(2, axis)))
            previous = current
        return torch.cat(bank, dim=1)
    generator = torch.Generator().manual_seed(RECIPE['render_seed'])
    angles = torch.rand(count, RECIPE['perturbed_views_per_object'], 3, generator=generator) * 2 - 1
    original_limit = RECIPE['max_angle_degrees']
    angles *= original_limit
    extra_count = recipe['perturbed_views_per_object'] - angles.shape[1]
    if extra_count == 0:
        return angles
    generator.manual_seed(recipe['extra_pose_seed'])
    extra = torch.rand(count, extra_count, 3, generator=generator) * 2 - 1
    limit = recipe['max_angle_degrees']
    axes = (torch.arange(count)[:, None] + torch.arange(extra_count)) % 3
    selected = extra.gather(2, axes[..., None])
    expanded = selected.sign() * (original_limit + selected.abs() * (limit - original_limit))
    extra = (extra * limit).scatter(2, axes[..., None], expanded)
    return torch.cat((angles, extra), dim=1)


def camera_transform(angles):
    """Map rays in the posed field back into the original object's coordinates."""
    from .mesh import camera_basis

    yaw, pitch, roll = angles
    return camera_basis(ISO[0] + yaw, ISO[1] + pitch, roll) @ camera_basis(*ISO).T


def pose_transforms(angles):
    matrices = torch.tensor([[camera_transform(degrees).tolist() for degrees in group]
                             for group in angles.tolist()], dtype=angles.dtype)
    identity = torch.eye(3, dtype=angles.dtype).expand(len(angles), 1, 3, 3)
    return torch.cat((identity, matrices), dim=1)


def matched_atlases(root, data, directory, recipe=RECIPE, prior_directory=None):
    """Cache reference views of each pose and retain completed rows on interruption."""
    from .mesh import render_mesh

    directory.mkdir(exist_ok=True)
    side = data['image'].shape[1]
    angles = pose_angles(len(data['specs']), recipe)
    cameras = [[camera_transform(degrees) for degrees in group] for group in angles.tolist()]
    paths = [directory / f'{row:03d}.pt' for row in range(len(angles))]
    missing = [row for row, path in enumerate(paths) if not path.is_file()]
    missing_data = dict(data, specs=[data['specs'][row] for row in missing])
    for row, obj in zip(missing, source_objects(root, missing_data)):
        if row % 10 == 0:
            print(f'Rendering rotation-matched targets for object {row + 1}/{len(angles)}', flush=True)
        prior = prior_directory / paths[row].name if prior_directory is not None else None
        posed = []
        if prior is not None and prior.is_file():
            previous = torch.load(prior, map_location='cpu', weights_only=True)
            if previous.shape != (RECIPE['perturbed_views_per_object'], 2 * side, 3 * side, 3):
                raise ValueError(f'Unexpected parent pose atlas shape at {prior}: {previous.shape}')
            posed.extend(previous.unbind())
        for camera in cameras[row][len(posed):]:
            views = [torch.from_numpy(render_mesh(obj, yaw, pitch, side, camera_transform=camera))
                     for _, yaw, pitch in FACES]
            rgb = [v[..., :3] * v[..., 3:] + (1 - v[..., 3:]) * v.new_tensor(BACKGROUND) for v in views]
            posed.append(torch.cat((torch.cat(rgb[:3], 1), torch.cat(rgb[3:], 1)), 0))
        with TemporaryDirectory(dir=directory) as temporary:
            staged = Path(temporary) / paths[row].name
            torch.save(torch.stack(posed), staged)
            staged.replace(paths[row])
    atlases = []
    for row, path in enumerate(paths):
        atlas = torch.load(path, map_location='cpu', weights_only=True)
        if atlas.shape != (angles.shape[1], 2 * side, 3 * side, 3):
            raise ValueError(f'Unexpected pose atlas shape at {path}: {atlas.shape}')
        atlases.append(torch.cat((data['multiview'][row, None], atlas)))
    matrices = torch.stack([torch.stack([torch.from_numpy(camera).float() for camera in group])
                            for group in cameras])
    identity = torch.eye(3).expand(len(angles), 1, 3, 3)
    return torch.stack(atlases), torch.cat((identity, matrices), dim=1)


def rotate_fields(fields, transforms):
    """Sample XYZ-ordered fields at inverse-rotated coordinates."""
    alpha = fields[..., 3:]
    packed = torch.cat((fields[..., :3] * alpha, alpha), dim=-1).permute(0, 4, 1, 2, 3)
    # grid_sample coordinate order is ZYX for these field tensors.
    matrices = torch.nn.functional.pad(transforms.flip((1, 2)), (0, 1))
    grid = affine_grid(matrices, packed.shape, align_corners=True)
    rotated = grid_sample(packed, grid, align_corners=True).permute(0, 2, 3, 4, 1)
    opacity = rotated[..., 3:]
    return torch.cat((rotated[..., :3] / opacity.clamp_min(1e-8), opacity), dim=-1)


def pose_bank(root, data, path, dataset_sha256, recipe=RECIPE, prior_path=None):
    path = Path(path)
    metadata = dict(recipe=recipe, dataset_sha256=dataset_sha256)
    side = data['image'].shape[1]
    count = len(data['specs'])
    variations = recipe['perturbed_views_per_object']
    if not path.is_file():
        angles = pose_angles(count, recipe)
        bank = torch.empty((count, variations + 1, side, side, 4))
        first_pose = 0
        if prior_path is not None and prior_path.is_file():
            previous = torch.load(prior_path, map_location='cpu', weights_only=True)
            first_pose = RECIPE['perturbed_views_per_object']
            if (previous['recipe'] != RECIPE or previous['dataset_sha256'] != dataset_sha256
                    or previous['bank'].shape != (count, first_pose + 1, side, side, 4)):
                raise ValueError(f'Parent source pose cache does not match: {prior_path}')
            bank[:, :first_pose + 1] = previous['bank']
        for row, obj in enumerate(source_objects(root, data)):
            if row % 10 == 0:
                print(f'Rendering source pose variants for object {row + 1}/{count}', flush=True)
            if first_pose == 0:
                bank[row, 0] = render_source(obj, side, (0, 0, 0))
            for index, angles_degrees in enumerate(angles[row, first_pose:].tolist(), start=first_pose + 1):
                bank[row, index] = render_source(obj, side, angles_degrees)
        with TemporaryDirectory(dir=path.parent) as temporary:
            staged = Path(temporary) / path.name
            torch.save(dict(metadata, bank=bank), staged)
            staged.replace(path)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    bank = saved['bank']
    if any(saved[key] != value for key, value in metadata.items()) or (
            bank.shape != (count, variations + 1, side, side, 4)):
        raise ValueError(f'Source pose cache does not match this recipe and dataset: {path}')
    canonical = bank[:, 0]
    reference = canonical[..., :3] + (1 - canonical[..., 3:]) * bank.new_tensor(BACKGROUND)
    torch.testing.assert_close(reference, data['image'], atol=2e-6, rtol=0)
    return bank


def draw_poses(count, variations, device, step, canonical_probability, max_shift_fraction):
    generator = torch.Generator(device=device).manual_seed(RECIPE['sampling_seed'] + step)
    draws = torch.rand((count, 4), device=device, generator=generator)
    indices = 1 + (draws[:, 0] * variations).long()
    indices = torch.where(draws[:, 1] < canonical_probability, 0, indices)
    shifts = (draws[:, 2:] * 2 - 1) * max_shift_fraction
    return indices, shifts


def sample_poses(images, bank, step, *, canonical_probability=RECIPE['canonical_probability'],
                 max_shift_fraction=RECIPE['max_shift_fraction'], background_recipe=BACKGROUND_RECIPE):
    indices, shifts = draw_poses(len(images), bank.shape[1] - 1, images.device, step,
                                canonical_probability, max_shift_fraction)
    rows = torch.arange(len(images), device=images.device)
    unshifted = bank[rows, indices]
    canonical = (indices == 0)[:, None, None, None]
    rgba = torch.where(canonical, unshifted, translate(unshifted, shifts))
    clear = 1 - rgba[..., 3:]
    rgb = rgba[..., :3] + clear * images.new_tensor(BACKGROUND)
    pose_image = unshifted[..., :3] + (1 - unshifted[..., 3:]) * images.new_tensor(BACKGROUND)
    source = training_images(torch.where(canonical, images, rgb), clear, step, recipe=background_recipe)
    return source, pose_image, indices


def posed_training_images(images, bank, step, *, background_recipe=BACKGROUND_RECIPE):
    return sample_poses(images, bank, step, background_recipe=background_recipe)[0]
