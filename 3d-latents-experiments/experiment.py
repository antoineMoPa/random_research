"""Experiment 000001: train and evaluate the 64³ RGBA voxel autoencoder."""
import argparse
from html import escape
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from dataset import CATALOG, ROOT, VOXELS, VoxelDataset, catalog_entries
from model import VoxelAutoencoder, reconstruction_loss

OUTPUT = ROOT / 'data/3d-latents/000001'


def save_json(path, data):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(data, indent=2) + '\n')
    pending.replace(path)


def normalized(batch, device):
    return batch.to(device, dtype=torch.float32, non_blocking=True) / 255


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    totals = torch.zeros(4, device=device)
    for batch in loader:
        target = normalized(batch, device)
        logits, coarse = model.decode_logits(model.encode(target), return_coarse=True)
        prediction = logits.sigmoid()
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
            reconstruction_loss(logits, target, coarse) * len(batch),
        ))
    keys = ('opacity_iou_at_0_5', 'alpha_weighted_rgb_rmse', 'opacity_mae', 'loss')
    return dict(zip(keys, (totals / len(loader.dataset)).tolist()))


def composite(rgba):
    # Look down +z. The volume is ordered XYZ and +y points up.
    alpha = rgba[3]
    transmittance = torch.cat((torch.ones_like(alpha[..., :1]), (1 - alpha[..., :-1]).cumprod(-1)), -1)
    rgb = (rgba[:3] * alpha * transmittance).sum(-1) + .15 * (1 - alpha).prod(-1)
    return (rgb.permute(2, 1, 0).flip(0) * 255).round().clamp(0, 255).byte().numpy()


@torch.inference_mode()
def save_report(model, validation, device, output, scores):
    rows = []
    for index in range(min(6, len(validation))):
        target = normalized(validation[index][None], device)
        reconstruction = model(target)[0].cpu()
        comparison = np.concatenate([composite(target[0].cpu()), composite(reconstruction)], axis=1)
        filename = f'validation-{index:02d}.png'
        Image.fromarray(comparison).resize((384, 192), Image.Resampling.NEAREST).save(output / filename)
        rows.append(f'<figure><img src="{filename}" width="384" height="192" '
                    f'alt="Target on the left and reconstruction on the right">'
                    f'<figcaption>{escape(validation.hashes[index][:12])}</figcaption></figure>')
    history = [scores['initial_validation'], *(row['validation'] for row in scores['epochs'])]
    metrics = ''.join('<tr>' + ''.join(f'<td>{value}</td>' for value in (
        index, *(f'{value:.5f}' for value in values.values()))) + '</tr>'
        for index, values in enumerate(history))
    page = f"""<!doctype html>
<meta charset="utf-8">
<title>{escape(output.name)} · Voxel autoencoder</title>
<style>
  body {{ font: 16px system-ui; max-width: 62rem; margin: 2rem auto; padding: 0 1rem; }}
  section {{ display: flex; flex-wrap: wrap; gap: 1rem; }}
  figure {{ margin: 0; }} img {{ max-width: 100%; height: auto; }}
  th, td {{ padding: .35rem .7rem; text-align: right; }}
</style>
<h1>{escape(output.name)} · Voxel autoencoder</h1>
<p>{scores['train_objects']} training objects and {scores['validation_objects']} held-out objects.
Held-out previews show the target on the left and the reconstruction on the right.</p>
<table><thead><tr><th>Epoch</th><th>Opacity IoU</th><th>RGB RMSE</th><th>Opacity MAE</th>
<th>Loss</th></tr></thead><tbody>{metrics}</tbody></table>
<section>{''.join(rows)}</section>
"""
    (output / 'standard_report_format.html').write_text(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=CATALOG)
    parser.add_argument('--voxels', type=Path, default=VOXELS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--validation-count', type=int)
    parser.add_argument('--spatial-latent', action='store_true')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.workers < 0:
        parser.error('epochs, batch size and threads must be positive, and workers nonnegative')
    if args.limit is not None and args.limit < 2:
        parser.error('limit must leave at least one object in each split')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Use --device cpu for a small smoke run.')
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    mixed_precision = device.type == 'cuda' and torch.cuda.is_bf16_supported()

    torch.set_num_threads(args.threads)
    seed = 173
    torch.manual_seed(seed)
    specs = catalog_entries(args.catalog)[:args.limit]
    if len(specs) < 2:
        parser.error('the catalog must provide at least two objects')
    held_out = args.validation_count if args.validation_count is not None else max(1, len(specs) // 20)
    if not 1 <= held_out < len(specs):
        parser.error('validation count must leave at least one object in each split')
    validation = VoxelDataset(args.voxels, specs[:held_out])
    train = VoxelDataset(args.voxels, specs[held_out:])
    generator = torch.Generator()
    loader_options = dict(batch_size=args.batch_size, num_workers=args.workers,
                          pin_memory=device.type == 'cuda')
    train_loader = DataLoader(train, shuffle=True, generator=generator, **loader_options)
    validation_loader = DataLoader(validation, **loader_options)
    architecture = dict(width=448, depth=4, latent_dim=256)
    if args.spatial_latent:
        architecture['spatial_latent'] = True
    model = VoxelAutoencoder(**architecture).to(device)
    learning_rate = .0003
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, fused=device.type == 'cuda')
    recipe = dict(
        architecture=architecture, fp32_parameter_bytes=sum(p.numel() * 4 for p in model.parameters()),
        seed=seed, learning_rate=learning_rate, batch_size=args.batch_size,
        loss=('fine_rgba_and_coarse_opacity' if args.spatial_latent else
              'weighted_opacity_bce_soft_dice_alpha_weighted_rgb_l1'),
        dataset=str(args.catalog.resolve()), voxels=str(args.voxels.resolve()),
        train_mesh_hashes=train.hashes, validation_mesh_hashes=validation.hashes,
    )
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / 'checkpoint.pt'
    if args.resume:
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        if state['recipe'] != recipe:
            parser.error('resume requires the same dataset, split, and training settings')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scores = state['scores']
    else:
        if checkpoint.exists():
            parser.error('use --resume or choose a new output directory')
        initial = evaluate(model, validation_loader, device)
        scores = dict(train_objects=len(train), validation_objects=len(validation),
                      initial_validation=initial, epochs=[])
        print(f'Initial held-out metrics {initial}', flush=True)
    save_json(output / 'recipe.json', recipe)
    for epoch in range(len(scores['epochs']) + 1, args.epochs + 1):
        model.train()
        generator.manual_seed(seed + epoch)
        total = torch.zeros((), device=device)
        for batch in train_loader:
            batch = normalized(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                logits, coarse = model.decode_logits(model.encode(batch), return_coarse=True)
            loss = reconstruction_loss(logits.float(), batch, None if coarse is None else coarse.float())
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        validation_scores = evaluate(model, validation_loader, device)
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


if __name__ == '__main__':
    main()
