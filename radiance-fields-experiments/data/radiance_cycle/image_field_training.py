"""Fit the source-conditioned field path on aligned single-image targets."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .core import Cycle, ISO, field_loss, ray_samples
from .deformation import coordinate_grid
from .experiment import _save_partial, training_image_batch
from .image_field import camera_axes
from .silhouette import camera_draws, mask_loss, opacity_renderer
from .source_degradation import degrade_sources


RECIPE = dict(seed=82026, batch_size=8, report_every=100, opacity_weight=0.02, depth_weight=0.01,
              alignment='source_camera_without_crop_or_shift', frozen_inherited_stages=True)


@torch.no_grad()
def surface_target(field, side):
    xyz, step = ray_samples(*ISO, side, 64, field.device)
    rays = xyz[..., [2, 1, 0]].reshape(1, side, side, 64, 3).expand(len(field), -1, -1, -1, -1)
    alpha = F.grid_sample(field[..., 3].unsqueeze(1), rays, align_corners=True)[:, 0]
    sigma = -torch.log1p(-alpha.clamp(0, 1 - 1e-6)) * ((field.shape[1] - 1) / 2)
    extinction = sigma * step.reshape(side, side, 1)
    transmission = F.pad(extinction.cumsum(-1)[..., :-1], (1, 0)).neg().exp()
    weights = transmission * -extinction.neg().expm1()
    eye = field.new_tensor(camera_axes()[2])
    depth = (xyz @ eye).reshape(side, side, 64) / math.sqrt(3)
    total = weights.sum(-1)
    return (weights * depth).sum(-1) / total.clamp_min(1e-6), total.clamp(0, 1)


def fit_image_field(data, config, source, directory, steps, learning_rate, device, *, deadline, launch_deadline):
    directory, source = Path(directory), Path(source).resolve()
    partial, source_path = directory / 'time-limit.pt', directory / 'source.json'
    resume = partial.is_file()
    if resume:
        prior = json.loads(source_path.read_text())
        if Path(prior['checkpoint']) != source.parent or prior['additional_steps'] != steps or prior['learning_rates'] != [learning_rate]:
            raise ValueError('The interrupted image-field run has a different training recipe')
    saved = torch.load(partial if resume else source, weights_only=True, mmap=True, map_location='cpu')
    model = Cycle(config).to(device).eval()
    model.stages.requires_grad_(False)
    if resume:
        if saved['config'] != asdict(config) or not 0 <= saved['step'] < steps:
            raise ValueError('The interrupted image-field checkpoint is incompatible')
        model.load_state_dict(saved['state'])
    else:
        prefix = tuple(f'stages.{stage}.' for stage in model.stages)
        inherited = {key: value for key, value in saved['state'].items() if key.startswith(prefix)}
        if saved['config'].get('image_field') == 'skip' and config.image_field == 'direct':
            inherited.update({key: value for key, value in saved['state'].items() if key.startswith('image_field.')})
        status = model.load_state_dict(inherited, strict=False)
        if status.unexpected_keys or any(not key.startswith('image_field.') for key in status.missing_keys):
            raise ValueError('Checkpoints disagree about the inherited image-field model')
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    start = saved['step'] if resume else 0
    if resume:
        optimizer.load_state_dict(saved['optimizer'])
    history = list(saved['history'])
    original_step = saved['step']
    del saved
    now = time.time()
    if now >= launch_deadline:
        raise TimeoutError('The experiment launch window has closed')
    if not resume:
        source_path.write_text(json.dumps(dict(checkpoint=str(source.parent), source_phase='post_joint',
            source_step=original_step, additional_steps=steps, started_at_epoch=now, device=str(device),
            learning_rates=[learning_rate]), indent=2))
    data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
    xyz = coordinate_grid(data['field'])
    recipe = data['source_degradation']
    silhouette = data['silhouette_training']
    selected = ('image', 'field', 'multiview', 'deformation_pose_transforms', 'deformation_object_heights',
                'source_overlay_weights')
    for step in range(start + 1, steps + 1):
        if time.time() >= deadline:
            _save_partial(model, optimizer, directory, 'post_joint', step - 1, history)
            raise TimeoutError('Saved partial image-field training state')
        generator = torch.Generator(device=device).manual_seed(RECIPE['seed'] + step)
        rows = torch.randperm(len(data['field']), device=device, generator=generator)[:RECIPE['batch_size']]
        batch = dict(data, **{key: data[key][rows] for key in selected if key in data})
        batch['orbit_source_bank'] = data['orbit_source_bank'].index_select(2, rows)
        with torch.no_grad():
            image, alpha, targets, _ = training_image_batch(batch, step, xyz, aligned=True)
            target = batch['field'] if targets is None else targets[1]
            image, _ = degrade_sources(image, alpha, batch['source_overlay_rgba'],
                                        batch['source_overlay_weights'], generator, recipe=recipe)
            base = None
            if config.image_field == 'skip':
                atlas = model.run(image, start='image_to_multiview', end='image_to_multiview')
                base = model.stage('multiview_to_field', atlas)
            want_depth, want_opacity = surface_target(target, image.shape[1])
        optimizer.zero_grad(set_to_none=True)
        shape, depth, opacity = model.image_field(image, base, with_surface=True)
        losses = dict(field=field_loss(shape, target, block_size=2), input_opacity=mask_loss(opacity, want_opacity),
                      input_depth=(F.smooth_l1_loss(depth, want_depth, reduction='none') * want_opacity).sum()
                      / want_opacity.sum().clamp_min(1))
        auxiliary = []
        count = silhouette['objects_per_step']
        for yaw, pitch in camera_draws(silhouette['cameras'], silhouette['seed'] + step, silhouette['pitch_limit']):
            camera = (yaw, pitch, silhouette['render_side'], silhouette['ray_steps'])
            with torch.no_grad():
                mask = opacity_renderer(target[:count], *camera)
            auxiliary.append(mask_loss(opacity_renderer(shape[:count], *camera), mask))
        losses['silhouette'] = torch.stack(auxiliary).mean()
        loss = (losses['field'] + RECIPE['opacity_weight'] * losses['input_opacity']
                + RECIPE['depth_weight'] * losses['input_depth'] + silhouette['loss_weight'] * losses['silhouette'])
        if not torch.isfinite(loss):
            raise RuntimeError('Image-field training loss became non-finite')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.image_field.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % RECIPE['report_every'] == 0 or step == steps:
            row = dict(phase='post_joint', step=step, **{name: float(value.detach()) for name, value in losses.items()})
            print('image field', step, ' '.join(f'{name}={row[name]:.5f}' for name in losses), flush=True)
            history.append(row)
            (directory / 'progress.json').write_text(json.dumps(row, indent=2))
            if step < steps:
                _save_partial(model, optimizer, directory, 'post_joint', step, history)
    checkpoint = directory / f'post_joint-{steps:05d}'
    checkpoint.mkdir(exist_ok=True)
    staged = checkpoint / 'training.tmp.pt'
    torch.save(dict(version=1, config=asdict(config), state=model.state_dict(), optimizer=optimizer.state_dict(),
                    phase='post_joint', step=steps, history=history), staged)
    staged.replace(checkpoint / 'training.pt')
    (directory / 'history.json').write_text(json.dumps(history, indent=2))
    return model
