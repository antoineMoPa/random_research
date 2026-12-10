"""Fit residual denoisers on the frozen generator's noisy predictions."""
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch
from torch.nn.functional import mse_loss

from .core import Cycle, _field_error_sums
from .deformation import coordinate_grid
from .experiment import _save_partial, training_image_batch
from .multiview_corruption import corrupt_atlases
from .source_degradation import degrade_sources


RECIPE = dict(width=16, batch_size=8, seed=76026, report_every=100,
              supervision='independent_residuals_after_generated_atlas_and_field',
              frozen_base=True)


def fit_denoisers(data, config, parent_checkpoint, directory, steps, learning_rate, device,
                  *, deadline, launch_deadline):
    directory = Path(directory)
    parent_checkpoint = Path(parent_checkpoint).resolve()
    partial = directory / 'time-limit.pt'
    source_path = directory / 'source.json'
    resume = partial.is_file()
    if resume:
        source = json.loads(source_path.read_text())
        if (Path(source['checkpoint']) != parent_checkpoint.parent or source['additional_steps'] != steps
                or source['learning_rates'] != [learning_rate]):
            raise ValueError('The interrupted denoising run has a different recipe')
    saved = torch.load(partial if resume else parent_checkpoint, weights_only=True, mmap=True, map_location='cpu')
    model = Cycle(config).to(device).eval()
    model.stages.requires_grad_(False)
    if resume:
        if saved['config'] != asdict(config) or saved['phase'] != 'post_joint' or not 0 <= saved['step'] < steps:
            raise ValueError('The interrupted denoising checkpoint has a different architecture or invalid step')
        model.load_state_dict(saved['state'])
    else:
        base = {name.removeprefix('stages.'): value for name, value in saved['state'].items()
                if name.startswith('stages.')}
        model.stages.load_state_dict(base)
        del base
        if saved['config'].get('denoiser_width'):
            for name, layer in model.denoisers.items():
                prefix = f'denoisers.{name}.'
                layer.load_narrower({key.removeprefix(prefix): value for key, value in saved['state'].items()
                                     if key.startswith(prefix)})
    parameters = list(model.denoisers.parameters())
    # Include frozen parameters in the optimizer layout for compatible future continuations.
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
        source_path.write_text(json.dumps(dict(checkpoint=str(parent_checkpoint.parent), source_phase='post_joint',
            source_step=original_step, additional_steps=steps, started_at_epoch=now, device=str(device),
            learning_rates=[learning_rate]), indent=2))
    data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
    xyz = coordinate_grid(data['field'])
    recipe = data['source_degradation']
    selected = ('image', 'field', 'multiview', 'deformation_pose_transforms', 'deformation_object_heights',
                'source_overlay_weights')
    field_block = max(1, 32 // config.denoiser_width)
    for step in range(start + 1, steps + 1):
        if time.time() >= deadline:
            _save_partial(model, optimizer, directory, 'post_joint', step - 1, history)
            raise TimeoutError('Training time limit reached with denoising state saved')
        generator = torch.Generator(device=device).manual_seed(RECIPE['seed'] + step)
        rows = torch.randperm(len(data['field']), device=device, generator=generator)[:RECIPE['batch_size']]
        batch = dict(data, **{key: data[key][rows] for key in selected if key in data})
        batch['orbit_source_bank'] = data['orbit_source_bank'].index_select(2, rows)
        with torch.no_grad():
            source, alpha, targets, _ = training_image_batch(batch, step, xyz)
            if targets is None:
                targets = (batch['multiview'], batch['field'], batch['image'])
            source, _ = degrade_sources(source, alpha, batch['source_overlay_rgba'],
                batch['source_overlay_weights'], generator, recipe=recipe)
            atlas = model.stages['image_to_multiview'](source)
            if 'multiview_corruption' in data:
                atlas = corrupt_atlases(atlas, data['multiview_corruption'], generator=generator)
        optimizer.zero_grad(set_to_none=True)
        refined_atlas = model.denoisers['image_to_multiview'](atlas)
        atlas_loss = mse_loss(refined_atlas, targets[0])
        if not torch.isfinite(atlas_loss):
            raise RuntimeError('Multiview denoising loss became non-finite')
        atlas_loss.backward()
        with torch.no_grad():
            field = model.stages['multiview_to_field'](refined_atlas.detach())
        target = targets[1]
        num_voxels = target[..., 3].numel()
        occupied = (target[..., 3] > 0).sum().clamp_min(1)
        field_loss_value = field.new_zeros(())
        for values, reference in zip(field.split(field_block), target.split(field_block)):
            prediction = model.denoisers['multiview_to_field'](values)
            alpha, l1, surface, rgb = _field_error_sums(prediction, reference)
            error = (alpha + 0.1 * l1) / num_voxels + (surface + rgb / 3) / occupied
            error.backward()
            field_loss_value += error.detach()
        if not torch.isfinite(field_loss_value):
            raise RuntimeError('Voxel denoising loss became non-finite')
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        if step == 1 or step % RECIPE['report_every'] == 0 or step == steps:
            row = dict(phase='post_joint', step=step, multiview_denoiser=float(atlas_loss.detach()),
                       voxel_denoiser=float(field_loss_value.detach()))
            print(f"denoisers {step} multiview={row['multiview_denoiser']:.5f} voxel={row['voxel_denoiser']:.5f}", flush=True)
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
