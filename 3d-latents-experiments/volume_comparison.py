"""Matched isometric comparisons for the two global RGBA voxel experiments."""
from html import escape
import json

from PIL import Image
import torch

from blocks import CATALOG, ROOT, catalog_entries, load_mesh, voxel2image
from dataset import FILLED_VOXELS, VoxelDataset
from image_to_latent import SourceImages, load_pipeline, save_report
from report import STYLE, metric_table
from voxel_artifacts import PatchContinuity, coverage_grid, edge_stats, edge_means


def read(path):
    return json.loads(path.read_text())


def save(image, path):
    pixels = image.permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().cpu().numpy()
    Image.fromarray(pixels).save(path)


@torch.inference_mode()
def comparison(output, device, *, run='000018'):
    previous = '000019' if run == '000020' else '000017'
    if output.resolve() == (ROOT/'data/3d-latents/experiment').resolve():
        previous = 'baseline'
    baseline = ROOT / 'data/3d-latents' / previous
    runs = [(run, output)]
    if (baseline / 'image2voxel/checkpoint.pt').exists():
        runs.insert(0, (previous, baseline))
    catalog = {s['source_sha256']: s for s in catalog_entries(CATALOG)}
    variants = [n for n, _ in runs]
    if '000017' in variants:
        variants.insert(1, 'control')
    correction = PatchContinuity().to(device)
    metrics = []
    steps = {}
    examples = {'pound egypt', 'Orange cartoon cat'}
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
        specs = [catalog[key] for key in split]
        grids = VoxelDataset(FILLED_VOXELS, specs)
        photos = SourceImages(CATALOG, specs)
        pipeline = load_pipeline(image / 'checkpoint.pt', voxel / 'checkpoint.pt', device)
        if number == '000017':
            control_scores = {}
            control_output = output / 'control'
            control_output.mkdir(exist_ok=True)
            train = [catalog[k] for k in recipe['train_mesh_hashes']]
            save_report(torch.nn.Sequential(pipeline, correction).eval(), CATALOG,
                        train, specs, device, control_output, control_scores)
            control_metrics = []
        for i, key in enumerate(split):
            steps.setdefault(key, {})
            grid = grids[i][None].to(device).float() / 255
            photo = photos[i][None].to(device).float() / 255
            if number == run:
                steps[key]['Input'] = edge_stats(grid, grid)
                if key in sample:
                    save(voxel2image(grid, side=288, alpha_aware=True)[0], output / f'{key}-voxel-input.png')
                if specs[i]['name'] in examples:
                    save(voxel2image(grid, side=288)[0], output / f'{key}-old.png')
                    path = output / f'{key}-coverage.png'
                    if not path.exists():
                        dense = coverage_grid(load_mesh(specs[i]))[None].to(device)
                        save(voxel2image(dense, side=288, alpha_aware=True)[0], path)
                if key in sample:
                    save(photo[0], output / f'{key}-image-input.png')
            for source, result in [('voxel', pipeline.voxel_model(grid)), ('image', pipeline(photo))]:
                if number == '000017':
                    corrected = correction(result)
                    steps[key]['control ' + source] = edge_stats(corrected, grid)
                    if key in sample:
                        save(voxel2image(corrected, side=288, alpha_aware=True)[0],
                             output / f'{key}-{source}-control.png')
                    if source == 'voxel':
                        alpha = grid[:, 3]
                        inside = alpha >= .5
                        estimate = corrected[:, 3] >= .5
                        iou = (inside & estimate).sum() / (inside | estimate).sum().clamp_min(1)
                        err = (corrected[:, :3] - grid[:, :3]).square().mean(1)
                        rmse = ((err * alpha).sum() / alpha.sum().clamp_min(1)).sqrt()
                        control_metrics.append(torch.stack([iou, rmse]))
                steps[key][number + ' ' + source] = edge_stats(result, grid)
                if key in sample:
                    save(voxel2image(result, side=288, alpha_aware=True)[0], output / f'{key}-{source}-{number}.png')
        if number == '000017':
            iou, rmse = torch.stack(control_metrics).mean(0)
            control = control_scores['image_to_3d']['unknown']
            metrics.append(['Control', metrics[-1][1], f'{iou:.4f}', f'{rmse:.4f}',
                            f"{control['silhouette_iou']:.4f}", f"{control['foreground_rgb_rmse']:.4f}"])
        del pipeline

    def seam_table(keys):
        rows = []
        for label in ['Input'] + [n + ' ' + source for source in ('voxel', 'image') for n in variants]:
            means = edge_means(sum(steps[k][label] for k in keys))
            rgb, opacity = means.tolist()
            rows.append([label, *(f'{v:.2f}' for v in rgb),
                         f'{rgb[0]/rgb[1]:.2f}×' if rgb[1] else '—',
                         *(f'{v:.2f}' for v in opacity)])
        return metric_table(['Grid', 'RGB edge', 'RGB nearby', 'Ratio', 'Alpha edge', 'Alpha nearby'], rows)

    measurements = {k: {label: edge_means(v).tolist() for label, v in data.items()}
                    for k, data in steps.items()}
    measurements['pooled'] = {label: edge_means(sum(steps[k][label] for k in split)).tolist()
                              for label in steps[split[0]]}
    (output / 'edge_steps.json').write_text(json.dumps(measurements, indent=2))
    title = 'Removing voxel patch seams'
    description = '''    000017 predicts each 8³ patch independently after attention. In 000018 the decoder
    assembles features on a 32³ grid, runs two 3D convolutions across boundaries,
    interpolates to 64³ and applies a final convolution. Both use tied transformers.
    Each run uses filled 64³ RGBA voxels, 8³ patches and a single 1,024-value code.
'''
    if run == '000019':
        title = 'Patch-free voxel reconstruction'
        description = '''000019 encodes the full 64³ RGBA grid with overlapping convolutions.
        A dense layer compresses the features to 1,024 values. Its transposed weights expand
        that code. Trilinear resizing and 3D convolutions reconstruct a single volume.
        The global code also predicts an RGB bias. No patch tokens, stitching or seam filter
        are used for 000019. The grid measurements test the former eight-voxel spacing.'''
    if run == '000020':
        title = 'One token per voxel'
        description = '''Each of the 262,144 voxel positions has 32 features. Encoder and decoder
        share the XYZ projection, slot embeddings, value projection and overlapping 3³ local attention.
        Global cross-attention connects all positions to 32 slots of 32 values. Only a single
        1,024-value code passes between stages. There is no spatial downsampling or seam filter.
        The comparison uses the convolutional model from 000019.'''
    parts = [f'''<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{run} · {title}</title><style>{STYLE}
    .views {{width:100%;table-layout:fixed}} .views img {{width:100%;display:block}}
    .views th:first-child {{width:12%}} .views th,.views td {{padding:3px;overflow-wrap:anywhere}}
    </style><main class="content"><h1>{run} · {title}</h1>
    <p>{description}
    Training uses six voxel epochs and twenty image epochs.
    The isometric renders below interpolate opacity-weighted colors for both runs.
    The score table retains the original renderer for comparability.</p>
    <p>Voxel metrics cover {len(split)} held-out objects. Image metrics cover novel views of
    the {len(sample)} objects below. Higher IoU and lower RGB error are better.</p>''',
    metric_table(['Run', 'Voxel parameters', 'Voxel IoU', 'Voxel RGB RMSE',
                  'Image silhouette IoU', 'Image RGB RMSE'], metrics),
    '<p><a href="voxel2voxel/standard_report_format.html">Voxel training</a> · '
    '<a href="image2voxel/standard_report_format.html">Image training and novel views</a></p>']
    if 'control' in variants:
        parts.append('<p>The control uses the trained 000017 model. A fixed filter penalizes sudden '
                     'changes of slope around patch boundaries in RGB and opacity logits. '
                     'It uses only the prediction and can soften real edges. '
                     '<a href="control/standard_report_format.html">Control novel views</a></p>')
    labels = {'baseline':'Accepted baseline', 'control': 'Control · Filtered', '000017' : '000017 · Patch output', '000018': '000018 · Volume',
              '000019': '000019 · Convolutions', '000020': '000020 · Attention'}
    parts.append('<h2>Eight-voxel spacing before rendering</h2><p>Mean absolute change in 8-bit units '
                 'across every eighth voxel versus the immediately neighboring steps. RGB uses pairs '
                 'occupied in the target. Alpha uses all pairs. A ratio near 1 means similar RGB changes '
                 'at both locations. A smooth but blurry reconstruction can also score near 1.</p>')
    parts.append(f'<h3>All {len(split)} held-out objects</h3>')
    parts.append(seam_table(split))
    for key in sorted(sample, key=lambda k: catalog[k]['name'] not in examples):
        parts.append(f'<h2>{escape(catalog[key]["name"])}</h2><table class="views">'
                     '<tr><th scope="col">Source</th><th scope="col">Input</th>')
        parts.extend(f'<th scope="col">{labels[n]}</th>' for n in variants)
        parts.append('</tr>')
        for source, title in [('voxel', 'Voxels'), ('image', 'RGB image')]:
            parts.append(f'<tr><th scope="row">{title}</th>')
            for col in ['input'] + variants:
                name = f'{key}-{source}-{col}.png'
                parts.append(f'<td><a href="{name}"><img src="{name}" alt="{title} · {col}"></a></td>')
            parts.append('</tr>')
        parts.append('</table>')
        if catalog[key]['name'] in examples:
            parts.append(seam_table([key]))
            parts.append('<h3>Input sampling and rendering only</h3>'
                         '<p>Left and middle use identical training voxels. The right view averages '
                         '3 × 3 × 3 fine samples per voxel from a 190³ filled grid. '
                         'This is a diagnostic preview, excluded from training.</p>'
                         '<table class="views"><tr><th scope="col">Test</th>'
                         '<th scope="col">Original rendering</th><th scope="col">Opacity-aware</th>'
                         '<th scope="col">Opacity-aware + supersampling</th></tr>'
                         '<tr><th scope="row">Input</th>')
            for name in ['old', 'voxel-input', 'coverage']:
                parts.append(f'<td><img src="{key}-{name}.png" alt="{name}"></td>')
            parts.append('</tr></table>')
    (output / 'report.html').write_text('\n'.join(parts) + '</main></html>')
    print(output / 'report.html')


if __name__ == '__main__':
    comparison(ROOT / 'data/3d-latents/000018', 'cuda' if torch.cuda.is_available() else 'cpu')
