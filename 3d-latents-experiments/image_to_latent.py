"""Fit an image encoder to frozen voxel latents and report image-to-3D results."""
import argparse
import hashlib
import html
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from dataset import CATALOG, ROOT, VOXELS, VoxelDataset, catalog_entries
from experiment import OUTPUT, normalized, save_json
from model import VoxelAutoencoder

sys.path.insert(0, str(ROOT / 'radiance-fields-experiments/data'))
from radiance_cycle.core import BACKGROUND, render_field
from radiance_cycle.mesh import load_object, render_mesh
from radiance_cycle.pose_evaluation import NOVEL

IMAGE_SIDE = 128
REPORT_SIDE = 128


class ImageEncoder(nn.Module):
    """Map upright RGB tensors in [0, 1] to the voxel latent space."""

    def __init__(self, latent_dim):
        super().__init__()
        layers = []
        for channels_in, channels_out in zip((3, 32, 64, 96, 160), (32, 64, 96, 160, 256)):
            layers.extend((nn.Conv2d(channels_in, channels_out, 3, stride=2, padding=1),
                           nn.GroupNorm(8, channels_out), nn.GELU()))
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((4, 4)))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(4 * 4 * 256, 512), nn.GELU(),
                                  nn.Linear(512, latent_dim))
        self.register_buffer('latent_mean', torch.zeros(latent_dim))
        self.register_buffer('latent_scale', torch.ones(latent_dim))

    def standardized_latent(self, image):
        image = F.interpolate(image, size=(IMAGE_SIDE, IMAGE_SIDE), mode='bilinear',
                              align_corners=False, antialias=True)
        return self.head(self.features(image * 2 - 1))

    def forward(self, image):
        return self.standardized_latent(image) * self.latent_scale + self.latent_mean


class ImageToVoxels(nn.Module):
    """Run image → latent → RGBA with just the input RGB tensor."""

    def __init__(self, encoder, voxel_model):
        super().__init__()
        self.encoder = encoder
        self.voxel_model = voxel_model

    def forward(self, image):
        return self.voxel_model.decode(self.encoder(image))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_voxel_model(checkpoint, device):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    recipe = state['recipe']
    model = VoxelAutoencoder(**recipe['architecture']).to(device).eval().requires_grad_(False)
    model.load_state_dict(state['model'])
    return model, recipe


def load_pipeline(image_checkpoint, voxel_checkpoint, device='cpu'):
    state = torch.load(image_checkpoint, map_location='cpu', weights_only=True)
    if digest(voxel_checkpoint) != state['recipe']['voxel_checkpoint_sha256']:
        raise ValueError('Image encoder checkpoint requires its paired voxel checkpoint')
    voxel_model, voxel_recipe = load_voxel_model(voxel_checkpoint, device)
    model = ImageEncoder(voxel_recipe['architecture']['latent_dim']).to(device)
    model.load_state_dict(state['model'])
    return ImageToVoxels(model, voxel_model).eval()


class SourceImages(Dataset):
    def __init__(self, native_catalog, specs, latents=None):
        native = torch.load(native_catalog, weights_only=True, map_location='cpu')
        entries = dict(zip((spec['source_sha256'] for spec in native['specs']),
                           native['rows'], strict=True))
        self.paths = [native_catalog.parent / entries[spec['source_sha256']] for spec in specs]
        self.latents = latents

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with np.load(self.paths[index], allow_pickle=False) as row:
            pixels = row['image']
        if pixels.ndim != 3 or pixels.shape[-1] != 3 or pixels.dtype != np.uint8:
            raise ValueError(f'Invalid source RGB image in {self.paths[index]}')
        image = torch.from_numpy(pixels).flip(0).permute(2, 0, 1)
        return image if self.latents is None else (image, self.latents[index])


@torch.no_grad()
def target_latents(voxel_model, dataset, device, workers):
    loader = DataLoader(dataset, batch_size=4, num_workers=workers)
    return torch.cat([voxel_model.encode(normalized(batch, device)).cpu() for batch in loader])


@torch.no_grad()
def save_report(pipeline, native_catalog, train, held_out, device, output, scores):
    cohorts = (('Known', train, 12), ('Unknown', held_out, 13))
    results = {}
    sections = []
    bg = np.asarray(BACKGROUND)
    for label, specs, count in cohorts:
        if len(specs) < count:
            raise ValueError(f'{label} cohort requires at least {count} distinct objects')
        sample = [specs[index] for index in np.linspace(0, len(specs) - 1, count, dtype=int)]
        images = SourceImages(native_catalog, sample)
        fields = []
        for image in images:
            fields.append(pipeline(normalized(image[None], device)).permute(0, 2, 3, 4, 1).cpu())
        panels = []
        rows = []
        for index, spec in enumerate(sample):
            image = images[index]
            field = fields[index].to(device)
            wrong_source = fields[(index + 1) % count].to(device)
            mesh = load_object(dict(spec, path=ROOT / spec['path']))
            tiles = [Image.fromarray(image.permute(1, 2, 0).numpy()).resize((REPORT_SIDE, REPORT_SIDE))]
            intersection = union = wrong_intersection = wrong_union = 0
            foreground_pixels = predicted_pixels = 0
            squared_error = 0.
            for camera in NOVEL:
                rgba = render_mesh(mesh, *camera, REPORT_SIDE)
                reference = rgba[..., :3] * rgba[..., 3:] + bg * (1 - rgba[..., 3:])
                rgb, opacity = render_field(field, *camera, side=REPORT_SIDE, steps=96, return_alpha=True)
                _, wrong_opacity = render_field(wrong_source, *camera, side=REPORT_SIDE, steps=96,
                                                 return_alpha=True)
                prediction = rgb[0].cpu().numpy()
                target_mask = rgba[..., 3] >= .5
                prediction_mask = opacity[0].cpu().numpy() >= .5
                wrong_mask = wrong_opacity[0].cpu().numpy() >= .5
                intersection += np.count_nonzero(target_mask & prediction_mask)
                union += np.count_nonzero(target_mask | prediction_mask)
                wrong_intersection += np.count_nonzero(target_mask & wrong_mask)
                wrong_union += np.count_nonzero(target_mask | wrong_mask)
                foreground_pixels += np.count_nonzero(target_mask)
                predicted_pixels += np.count_nonzero(prediction_mask)
                squared_error += np.square(prediction[target_mask] - reference[target_mask]).sum()
                tiles.extend(Image.fromarray(np.uint8(np.clip(tile[::-1], 0, 1) * 255 + .5))
                             for tile in (reference, prediction))
            key = spec['source_sha256']
            name = spec.get('name') or spec.get('source_object') or key
            silhouette = float(intersection / max(union, 1))
            rmse = float(np.sqrt(squared_error / max(3 * foreground_pixels, 1)))
            rows.append(dict(name=name, source_sha256=key, silhouette_iou=silhouette,
                             foreground_rgb_rmse=rmse,
                             wrong_source_iou=wrong_intersection / max(wrong_union, 1),
                             silhouette_area_ratio=predicted_pixels / max(foreground_pixels, 1)))
            comparison = Image.new('RGB', (REPORT_SIDE * len(tiles), REPORT_SIDE))
            for column, tile in enumerate(tiles):
                comparison.paste(tile, (REPORT_SIDE * column, 0))
            comparison.save(output / f'{key}.png')
            np.savez_compressed(output / f'{key}.npz',
                                rgba=(field[0] * 255).round().to(torch.uint8).cpu().numpy())
            panels.append(f'<figure><figcaption>{html.escape(name)} · IoU {silhouette:.3f} · '
                          f'RGB RMSE {rmse:.3f} · <a href="{key}.npz" download>RGBA grid</a></figcaption>'
                          f'<img src="{key}.png" loading="lazy" width="{comparison.width}" '
                          f'height="{comparison.height}" alt="Source image and three pairs of target '
                          'and predicted novel views"></figure>')
        summary = {key: mean(row[key] for row in rows) for key in (
            'silhouette_iou', 'foreground_rgb_rmse', 'wrong_source_iou', 'silhouette_area_ratio')}
        results[label.lower()] = dict(**summary, objects=rows)
        headings = ['Input', *(heading for index in range(1, 4)
                                for heading in (f'Mesh {index}', f'Prediction {index}'))]
        columns = ''.join(f'<span>{heading}</span>' for heading in headings)
        sections.append(f'<section><h2>{label} objects ({len(rows)})</h2>'
                        f'<p>Mean silhouette IoU {summary["silhouette_iou"]:.3f} · '
                        f'Mean foreground RGB RMSE {summary["foreground_rgb_rmse"]:.3f} · '
                        f'Wrong-source IoU {summary["wrong_source_iou"]:.3f} · '
                        f'Predicted silhouette area {summary["silhouette_area_ratio"]:.2f}× reference</p>'
                        f'<div class="columns">{columns}</div>{"".join(panels)}</section>')
    scores['image_to_3d'] = results
    save_json(output / 'scores.json', scores)
    (output / 'standard_report_format.html').write_text(f"""<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(output.name)} · Image to 3D</title>
<style>
body {{ font: 16px system-ui; margin: 2rem auto; padding: 0 1rem; max-width: 60rem; }}
section {{ margin-top: 2rem; }}
.columns {{ display: grid; grid-template-columns: repeat(7, 1fr); max-width: 896px;
            text-align: center; font-size: .8rem; gap: .15rem; }}
figure {{ margin: 1rem 0; }}
figcaption {{ margin-bottom: .25rem; }}
img {{ max-width: 100%; height: auto; display: block; }}
</style>
<h1>{html.escape(output.name)} · Image to 3D</h1>
<p>One image produces one 64³ RGBA grid. Each row compares three novel views of that
grid with renders of the source mesh. Known meshes were seen by both models. Unknown
meshes were held out from both models.</p>
<p>Wrong-source IoU pairs each target mesh with the prediction for the next input in its cohort.
Silhouettes use an opacity threshold of 0.5.</p>
{''.join(sections)}
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=CATALOG)
    parser.add_argument('--voxels', type=Path, default=VOXELS)
    parser.add_argument('--voxel-checkpoint', type=Path, default=OUTPUT / 'checkpoint.pt')
    parser.add_argument('--output', type=Path, default=OUTPUT.with_name('000002'))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0:
        parser.error('epochs and batch size must be positive, and workers nonnegative')
    torch.set_num_threads(4)
    seed = 473
    torch.manual_seed(seed)
    device = torch.device(args.device)
    voxel_model, voxel_recipe = load_voxel_model(args.voxel_checkpoint, device)
    entries = {spec['source_sha256']: spec for spec in catalog_entries(args.catalog)}
    train = [entries[key] for key in voxel_recipe['train_mesh_hashes']]
    held_out = [entries[key] for key in voxel_recipe['validation_mesh_hashes']]
    if len(train) < 12 or len(held_out) < 13 or set(voxel_recipe['train_mesh_hashes']) & set(
            voxel_recipe['validation_mesh_hashes']):
        parser.error('the voxel checkpoint needs disjoint cohorts of at least 12 known and 13 unknown meshes')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / 'checkpoint.pt'
    if checkpoint.exists() and not args.resume:
        parser.error('use --resume or choose a new output directory')

    model = ImageEncoder(voxel_recipe['architecture']['latent_dim']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005)
    recipe = dict(
        voxel_checkpoint_sha256=digest(args.voxel_checkpoint), input_side=IMAGE_SIDE, seed=seed,
        catalog=str(args.catalog.resolve()), batch_size=args.batch_size, learning_rate=.0005,
        train_mesh_hashes=voxel_recipe['train_mesh_hashes'],
        validation_mesh_hashes=voxel_recipe['validation_mesh_hashes'],
    )
    scores = dict(epochs=[])
    if args.resume:
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['recipe'] != recipe:
            parser.error('resume requires the same voxel checkpoint, split, and training settings')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scores = state['scores']
    save_json(output / 'recipe.json', recipe)
    if len(scores['epochs']) < args.epochs:
        print(f'Encoding target latents for {len(train)} known and {len(held_out)} unknown objects', flush=True)
        train_latents = target_latents(voxel_model, VoxelDataset(args.voxels, train), device, args.workers)
        held_out_latents = target_latents(voxel_model, VoxelDataset(args.voxels, held_out), device, args.workers)
        model.latent_mean.copy_(train_latents.mean(0))
        model.latent_scale.copy_(train_latents.std(0, unbiased=False).clamp_min(.01))
        location, scale = model.latent_mean.cpu(), model.latent_scale.cpu()
        generator = torch.Generator()
        common = dict(batch_size=args.batch_size, num_workers=args.workers)
        train_loader = DataLoader(SourceImages(args.catalog, train, (train_latents - location) / scale),
                                  shuffle=True, generator=generator, **common)
        val_loader = DataLoader(SourceImages(args.catalog, held_out, (held_out_latents - location) / scale),
                                **common)
        for epoch in range(len(scores['epochs']) + 1, args.epochs + 1):
            model.train()
            generator.manual_seed(seed + epoch)
            total = torch.zeros((), device=device)
            for image, target in train_loader:
                prediction = model.standardized_latent(normalized(image, device))
                loss = F.mse_loss(prediction, target.to(device))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(image)
            model.eval()
            with torch.no_grad():
                validation = torch.zeros((), device=device)
                for image, target in val_loader:
                    prediction = model.standardized_latent(normalized(image, device))
                    validation += F.mse_loss(prediction, target.to(device)) * len(image)
            scores['epochs'].append(dict(epoch=epoch, train_latent_mse=(total / len(train)).item(),
                                         validation_latent_mse=(validation / len(held_out)).item()))
            pending = output / 'checkpoint.pending'
            torch.save(dict(recipe=recipe, scores=scores, model=model.state_dict(),
                            optimizer=optimizer.state_dict()), pending)
            pending.replace(checkpoint)
            save_json(output / 'scores.json', scores)
            print(f'Epoch {epoch} {scores["epochs"][-1]}', flush=True)
    save_report(ImageToVoxels(model, voxel_model).eval(), args.catalog, train, held_out,
                device, output, scores)
    print(f'Report {output / "standard_report_format.html"}', flush=True)


if __name__ == '__main__':
    main()
