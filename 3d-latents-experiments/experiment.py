"""Experiment 000001: train and evaluate the 64³ RGBA voxel autoencoder."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from blocks import build_standard_report
from dataset import CATALOG, ROOT, VOXELS, VoxelDataset, catalog_entries
from model import DEFAULT_LATENT_DIM, SDF_SCALE, VoxelAutoencoder, reconstruction_loss

OUTPUT = ROOT / 'data/3d-latents/000001'


def save_json(path, data):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(data, indent=2) + '\n')
    pending.replace(path)


def normalized(batch, device):
    values = batch.to(device, dtype=torch.float32, non_blocking=True)
    return values if batch.size(1) == 5 else values / 255


@torch.inference_mode()
def evaluate(model, loader, device, *, coarse_supervision=True):
    model.eval()
    totals = torch.zeros(4, device=device)
    distance_error = torch.zeros((), device=device)
    for batch in loader:
        target = normalized(batch, device)
        logits, coarse = model.decode_logits(model.encode(target), return_coarse=True)
        prediction = logits[:, :4].sigmoid()
        if model.channels == 5:
            distance_error += (logits[:, 4] * SDF_SCALE - target[:, 4]).abs().mean() * len(batch)
        alpha = target[:, 3]
        axes = (1, 2, 3)
        foreground = alpha >= .5
        estimate = prediction[:, 3] >= .5
        intersection = (foreground & estimate).sum(axes)
        union = (foreground | estimate).sum(axes)
        rgb_mse = (prediction[:, :3] - target[:, :3]).square().mean(1)
        totals += torch.stack((
            (intersection / union.clamp_min(1)).sum(),
            ((rgb_mse * alpha).sum(axes) / alpha.sum(axes).clamp_min(1)).sqrt().sum(),
            (prediction[:, 3] - alpha).abs().mean(axes).sum(),
            reconstruction_loss(logits, target, coarse, coarse_supervision=coarse_supervision,
                                fine_rgba=getattr(model, 'fine_rgba', False)) * len(batch),
        ))
    keys = ('opacity_iou_at_0_5', 'alpha_weighted_rgb_rmse', 'opacity_mae', 'loss')
    result = dict(zip(keys, (totals / len(loader.dataset)).tolist()))
    if model.channels == 5:
        result['sdf_mae_voxels'] = (distance_error / len(loader.dataset)).item()
    return result


def composite(rgba):
    # Look down +z. The volume is ordered XYZ and +y points up.
    alpha = rgba[3]
    transmittance = torch.cat((torch.ones_like(alpha[..., :1]), (1 - alpha[..., :-1]).cumprod(-1)), -1)
    rgb = (rgba[:3] * alpha * transmittance).sum(-1) + .15 * (1 - alpha).prod(-1)
    return (rgb.permute(2, 1, 0).flip(0) * 255).round().clamp(0, 255).byte().numpy()


@torch.inference_mode()
def save_report(model, validation, device, output, scores):
    for index in range(min(6, len(validation))):
        target = normalized(validation[index][None], device)
        reconstruction = model(target)[0].cpu()
        comparison = np.concatenate([composite(target[0].cpu()), composite(reconstruction)], axis=1)
        filename = f'validation-{index:02d}.png'
        Image.fromarray(comparison).resize((384, 192), Image.Resampling.NEAREST).save(output / filename)
    build_standard_report(output, scores, validation.hashes)


def main(argv=None, *, architecture=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=CATALOG)
    parser.add_argument('--voxels', type=Path, default=VOXELS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--validation-count', type=int)
    parser.add_argument('--latent-dim', type=int, default=DEFAULT_LATENT_DIM, help='Number of values in the global code (default %(default)s)')
    parser.add_argument('--local-latents', action='store_true')
    parser.add_argument('--no-coarse-supervision', action='store_true',
                        help='Train the spatial decoder using full-resolution targets only')
    parser.add_argument('--spatial-latent', action='store_true')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--report-only', action='store_true', help='Build HTML from saved results')
    if architecture:
        parser.set_defaults(latent_dim=architecture.get('latent_dim', DEFAULT_LATENT_DIM),
                            local_latents=bool(architecture.get('local_dim')),
                            spatial_latent=architecture.get('spatial_latent', False))
    args = parser.parse_args(argv)
    if args.report_only:
        print(build_standard_report(args.output))
        return
    architecture = dict(architecture or {'width': 448, 'depth': 4})
    architecture['latent_dim'] = args.latent_dim
    if args.local_latents:
        architecture.setdefault('local_dim', 16)
    if args.spatial_latent or args.local_latents:
        architecture['spatial_latent'] = True
    options = vars(args).copy()
    for key in ('latent_dim', 'local_latents', 'spatial_latent', 'report_only'):
        del options[key]
    try:
        voxel2voxel(architecture=architecture, **options)
    except ValueError as error:
        parser.error(str(error))


def update_voxel_batch(model, optimizer, batch, *, mixed_precision, coarse_supervision):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=batch.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
        logits, coarse = model.decode_logits(model.encode(batch), return_coarse=True)
    loss = reconstruction_loss(logits.float(), batch, None if coarse is None else coarse.float(),
                               coarse_supervision=coarse_supervision,
                               fine_rgba=getattr(model, 'fine_rgba', False))
    loss.backward()
    optimizer.step()
    return loss


def voxel2voxel(*, output, catalog=CATALOG, voxels=VOXELS, device='cuda', limit=None,
                validation_count=None, architecture=None, no_coarse_supervision=False,
                epochs=8, batch_size=4, workers=2, threads=4, resume=False,
                model_factory=VoxelAutoencoder, train_batch=None):
    """Fit a voxel autoencoder and return the checkpoint for the next stage."""
    architecture = dict(architecture or {})
    if architecture.get('kind') == 'voxel_attention':
        from voxel_attention import VoxelAttention
        model_factory = VoxelAttention
    elif architecture.get('kind') == 'conv_voxel':
        from conv_voxel import ConvVoxel
        model_factory = ConvVoxel
    else:
        architecture = {'width': 448, 'depth': 4, **architecture}
    architecture.setdefault('latent_dim', DEFAULT_LATENT_DIM)
    if min(epochs, batch_size, threads) < 1 or workers < 0:
        raise ValueError('epochs, batch size and threads must be positive, and workers nonnegative')
    if architecture['latent_dim'] < 1:
        raise ValueError('latent dimension must be positive')
    if limit is not None and limit < 2:
        raise ValueError('limit must leave at least one object in each split')
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable. Use --device cpu for a small smoke run.')
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    mixed_precision = device.type == 'cuda' and torch.cuda.is_bf16_supported()

    torch.set_num_threads(threads)
    seed = 173
    torch.manual_seed(seed)
    specs = catalog_entries(catalog)[:limit]
    if len(specs) < 2:
        raise ValueError('the catalog must provide at least two objects')
    held_out = validation_count if validation_count is not None else max(1, len(specs) // 20)
    if not 1 <= held_out < len(specs):
        raise ValueError('validation count must leave at least one object in each split')
    sdf = architecture.get("sdf", False)
    validation = VoxelDataset(voxels, specs[:held_out], sdf=sdf)
    train = VoxelDataset(voxels, specs[held_out:], sdf=sdf)
    generator = torch.Generator()
    loader_options = dict(batch_size=batch_size, num_workers=workers,
                          pin_memory=device.type == 'cuda')
    train_loader = DataLoader(train, shuffle=True, generator=generator, **loader_options)
    validation_loader = DataLoader(validation, **loader_options)
    model = model_factory(**{k: v for k, v in architecture.items() if k != 'kind'}).to(device)
    learning_rate = .0003
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, fused=device.type == 'cuda')
    recipe = dict(
        architecture=architecture, fp32_parameter_bytes=sum(p.numel() * 4 for p in model.parameters()),
        seed=seed, learning_rate=learning_rate, batch_size=batch_size,
        loss=('fine_rgba_and_coarse_opacity' if architecture.get('spatial_latent') else
              'weighted_opacity_bce_soft_dice_alpha_weighted_rgb_l1'),
        dataset=str(catalog.resolve()), voxels=str(voxels.resolve()),
        train_mesh_hashes=train.hashes, validation_mesh_hashes=validation.hashes,
    )
    coarse_supervision = not no_coarse_supervision
    if architecture.get('spatial_latent') and not coarse_supervision:
        recipe['loss'] = 'fine_rgba'
    if getattr(model, 'fine_rgba', False):
        recipe['loss'] = 'fine_rgba'
    if sdf:
        recipe['loss'] += '_plus_sdf_l1'
        recipe['sdf_scale_voxels'] = SDF_SCALE
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / 'checkpoint.pt'
    if resume:
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        if state['recipe'] != recipe:
            raise ValueError('resume requires the same dataset, split, and training settings')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scores = state['scores']
    else:
        if checkpoint.exists():
            raise ValueError('use --resume or choose a new output directory')
        initial = evaluate(model, validation_loader, device, coarse_supervision=coarse_supervision)
        scores = dict(train_objects=len(train), validation_objects=len(validation),
                      initial_validation=initial, epochs=[])
        print(f'Initial held-out metrics {initial}', flush=True)
    save_json(output / 'recipe.json', recipe)
    update = train_batch or update_voxel_batch
    for epoch in range(len(scores['epochs']) + 1, epochs + 1):
        model.train()
        generator.manual_seed(seed + epoch)
        total = torch.zeros((), device=device)
        for batch in train_loader:
            batch = normalized(batch, device)
            loss = update(model, optimizer, batch, mixed_precision=mixed_precision,
                          coarse_supervision=coarse_supervision)
            total += loss.detach() * len(batch)
        validation_scores = evaluate(model, validation_loader, device, coarse_supervision=coarse_supervision)
        scores['epochs'].append(dict(epoch=epoch, train_loss=(total / len(train)).item(),
                                     validation=validation_scores))
        pending = output / 'checkpoint.pending'
        torch.save(dict(recipe=recipe, scores=scores, model=model.state_dict(),
                        optimizer=optimizer.state_dict()), pending)
        pending.replace(checkpoint)
        save_json(output / 'scores.json', scores)
        print(f'Epoch {epoch} {scores["epochs"][-1]}', flush=True)
    save_json(output / 'scores.json', scores)
    save_report(model, validation, device, output, scores)
    return checkpoint


if __name__ == '__main__':
    main()
