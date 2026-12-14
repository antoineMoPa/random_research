"""Matched isometric comparisons for the two global RGBA voxel experiments."""
from html import escape
import json

from PIL import Image
import torch

from blocks import CATALOG, ROOT, catalog_entries, voxel2image
from dataset import FILLED_VOXELS, VoxelDataset
from image_to_latent import SourceImages, load_pipeline
from report import STYLE, metric_table


def read(path):
    return json.loads(path.read_text())


def save(image, path):
    pixels = image.permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().cpu().numpy()
    Image.fromarray(pixels).save(path)


@torch.inference_mode()
def comparison(output, device):
    baseline = ROOT / 'data/3d-latents/000013'
    runs = [('000017', output)]
    if (baseline / 'image2voxel/checkpoint.pt').exists():
        runs.insert(0, ('000013', baseline))
    catalog = {s['source_sha256']: s for s in catalog_entries(CATALOG)}
    metrics = []
    sample = None
    for number, folder in runs:
        voxel, image = folder / 'voxel2voxel', folder / 'image2voxel'
        recipe = read(voxel / 'recipe.json')
        validation = read(voxel / 'scores.json')['epochs'][-1]['validation']
        unknown = read(image / 'scores.json')['image_to_3d']['unknown']
        keys = [row['source_sha256'] for row in unknown['objects']]
        if not set(keys) <= set(recipe['validation_mesh_hashes']):
            raise ValueError('Comparison requires held-out objects')
        if sample is None:
            sample = keys
            split = recipe['validation_mesh_hashes']
        elif sample != keys or split != recipe['validation_mesh_hashes']:
            raise ValueError('Held-out objects differ between runs')
        metrics.append([number, f"{recipe['fp32_parameter_bytes'] // 4:,}",
                        f"{validation['opacity_iou_at_0_5']:.4f}",
                        f"{validation['alpha_weighted_rgb_rmse']:.4f}",
                        f"{unknown['silhouette_iou']:.4f}", f"{unknown['foreground_rgb_rmse']:.4f}"])
        specs = [catalog[key] for key in keys]
        grids = VoxelDataset(FILLED_VOXELS, specs)
        photos = SourceImages(CATALOG, specs)
        pipeline = load_pipeline(image / 'checkpoint.pt', voxel / 'checkpoint.pt', device)
        for i, key in enumerate(keys):
            grid = grids[i][None].to(device).float() / 255
            photo = photos[i][None].to(device).float() / 255
            if number == '000017':
                save(voxel2image(grid, side=288)[0], output / f'{key}-voxel-input.png')
                save(photo[0], output / f'{key}-image-input.png')
            for source, result in [('voxel', pipeline.voxel_model(grid)), ('image', pipeline(photo))]:
                save(voxel2image(result, side=288)[0], output / f'{key}-{source}-{number}.png')
        del pipeline

    parts = [f'''<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>000017 · Shared voxel transformers</title><style>{STYLE}
    .views {{width:100%;table-layout:fixed}} .views img {{width:100%;display:block}}
    .views th:first-child {{width:12%}} .views th,.views td {{padding:3px;overflow-wrap:anywhere}}
    </style><main class="content"><h1>000017 · Shared voxel transformers</h1>
    <p>The decoder reuses the four encoder transformer blocks in reverse order.
    Each run uses filled 64³ RGBA voxels, 8³ patches and a single 1,024-value code.
    Training uses six voxel epochs and twenty image epochs.</p>
    <p>Voxel metrics cover {len(split)} held-out objects. Image metrics cover novel views of
    the {len(sample)} objects below. Higher IoU and lower RGB error are better.</p>''',
    metric_table(['Run', 'Voxel parameters', 'Voxel IoU', 'Voxel RGB RMSE',
                  'Image silhouette IoU', 'Image RGB RMSE'], metrics),
    '<p><a href="voxel2voxel/standard_report_format.html">Voxel training</a> · '
    '<a href="image2voxel/standard_report_format.html">Image training and novel views</a></p>']
    labels = {'000013': '000013 · Independent', '000017': '000017 · Shared'}
    for key in sample:
        parts.append(f'<h2>{escape(catalog[key]["name"])}</h2><table class="views">'
                     '<tr><th scope="col">Source</th><th scope="col">Input</th>')
        parts.extend(f'<th scope="col">{labels[n]}</th>' for n, _ in runs)
        parts.append('</tr>')
        for source, title in [('voxel', 'Voxels'), ('image', 'RGB image')]:
            parts.append(f'<tr><th scope="row">{title}</th>')
            for col in ['input'] + [n for n, _ in runs]:
                name = f'{key}-{source}-{col}.png'
                parts.append(f'<td><a href="{name}"><img src="{name}" alt="{title} · {col}"></a></td>')
            parts.append('</tr>')
        parts.append('</table>')
    (output / 'report.html').write_text('\n'.join(parts) + '</main></html>')
    print(output / 'report.html')


if __name__ == '__main__':
    comparison(ROOT / 'data/3d-latents/000017', 'cuda' if torch.cuda.is_available() else 'cpu')
