"""Train and export both stages of the composed-scene image-to-voxel pipeline."""
import argparse
import base64
import re
from html import escape
from importlib import import_module
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

scenes = import_module('000120')
fields = scenes.previous
training = scenes.training
from architecture_122 import ARCHITECTURE_CSS, architecture_html
from latent_report import export_state
from radiance_cycle.core import BACKGROUND, ISO, render_field
from radiance_cycle.data import surface_field
from radiance_cycle.pose_evaluation import NOVEL, cohorts, target_images

NUMBER = 122
LATENT_DIM = 4096
IMAGE_STEPS = 30000
IMAGE_LR = .00077
IMAGE_MIN_LR = .000055
SEED = 101


def save_checkpoint(path, **record):
    pending = path.with_suffix('.pending')
    torch.save(record, pending)
    pending.replace(path)


def build_model(dim, model_type=training.LatentFields):
    architecture = training.read(training.DATA / '117/provenance.json')['config']
    config = dict(training.read(training.PARENT / 'provenance.json')['config'], width=architecture['width'])
    model = model_type(training.Config.from_dict(config), architecture['latent_widths'],
                       architecture['rgba_width'], latent_dim=dim)
    model.stages.clear()
    return model


def quantize(images):
    return images.mul(255).round().clamp(0, 255).byte()


@torch.no_grad()
def cache_image_targets(model, corpus, pairs, quads, *, retain_fields=False, code_cache=None):
    sparse_fields, originals = fields.cache_inputs(corpus, pairs)
    total = len(sparse_fields) + len(quads)
    latent_dim = model.field_encoder[-1].normalized_shape[0]
    if code_cache is None:
        codes = torch.empty(total, latent_dim, device='cuda')
    else:
        # Host-backed FP32 cache avoids a large persistent GPU allocation;
        # every latent scalar retains its original precision.
        codes = torch.from_file(str(code_cache), shared=True, size=total*latent_dim,
                                dtype=torch.float32).view(total, latent_dim)
        print(f'Using {codes.numel()*4/2**30:.2f} GiB memory-mapped FP32 latent cache',flush=True)
    images = torch.empty(total, 64, 64, 3, dtype=torch.uint8, device='cuda')
    images[:len(corpus)] = quantize(originals)
    quad_fields = []
    span = 16
    for start in range(0, total, span):
        stop = min(start + span, total)
        target = torch.zeros(stop - start, 64**3, 4, device='cuda')
        for dest, index in zip(target, range(start, stop), strict=True):
            if index < len(sparse_fields):
                indices, rgba = sparse_fields[index]
                dest[indices.long()] = rgba.float()
            else:
                group, angle = quads[index - len(sparse_fields)]
                quad = scenes.four_object_scene([sparse_fields[member] for member in group], angle)
                dest.copy_(quad.reshape(-1, 4))
                if retain_fields:
                    quad_fields.append(tuple(value.cpu() for value in fields.sparse(quad)))
        target = target.view(-1, 64, 64, 64, 4)
        codes[start:stop].copy_(model.encode(target).to(codes.device))
        first_scene = max(0, len(corpus) - start)
        if first_scene < len(target):
            images[start + first_scene:stop] = quantize(render_field(target[first_scene:], *ISO, side=64))
        if start % 2048 == 0 or stop == total:
            print(f'Cached {stop:,}/{total:,} image and latent targets', flush=True)
    if retain_fields:
        host_fields = [tuple(value.cpu() for value in row) for row in sparse_fields]
        return images, codes, host_fields + quad_fields
    return images, codes


def translate_images(rgb, shifts, background):
    """Translate each source image by integer pixels, filling the uncovered edges."""
    batch, height, width, _ = rgb.shape
    dy, dx = shifts.unbind(-1)
    y = torch.arange(height, device=rgb.device)[None, :, None] - dy[:, None, None]
    x = torch.arange(width, device=rgb.device)[None, None, :] - dx[:, None, None]
    valid = (y >= 0) & (y < height) & (x >= 0) & (x < width)
    translated = rgb[torch.arange(batch, device=rgb.device)[:, None, None],
                     y.clamp(0, height - 1), x.clamp(0, width - 1)]
    return torch.where(valid[..., None], translated, background)


def noisy_background(rgb, background, matte, probability, strength, generator, diverse=False):
    """Vary background texture only; keep the object's original pixels and target."""
    batch, side, _, _ = rgb.shape
    device = rgb.device
    mask = (quantize(rgb) == matte).all(-1, keepdim=True)
    selected = torch.rand((batch,1,1,1), device=device, generator=generator) < probability
    noise = torch.randn(rgb.shape, device=device, generator=generator)
    dark = (background + strength*noise).clamp(0,1)
    colors = torch.rand((batch,2,3), device=device, generator=generator)*.8+.1
    stripe = (torch.arange(side,device=device)//8%2).long()
    patterned = colors[:,stripe][:,None].expand_as(rgb)
    patterned = (patterned + .03*noise).clamp(0,1)
    uniform = torch.rand(rgb.shape,device=device,generator=generator)
    mix = torch.randint(0,5 if diverse else 3,(batch,1,1,1),device=device,generator=generator)
    texture = torch.where(mix==0,dark,torch.where(mix==1,patterned,uniform))
    if diverse:
        solid = torch.rand((batch,1,1,3),device=device,generator=generator).expand_as(rgb)
        # Include bright studio backgrounds and spatially varying, image-like colors.
        white = torch.rand((batch,1,1,1),device=device,generator=generator)<.25
        solid = torch.where(white,torch.ones_like(solid),solid)
        coarse = torch.rand((batch,3,4,4),device=device,generator=generator)
        smooth = F.interpolate(coarse,size=(side,side),mode='bilinear',align_corners=False).movedim(1,-1)
        smooth = (smooth+.025*noise).clamp(0,1)
        texture = torch.where(mix==3,solid,torch.where(mix==4,smooth,texture))
    return torch.where(mask & selected,texture,rgb)


def balanced_target_ids(counts, offsets, update_index, batch, generator):
    """Cycle equally across scene groups, sampling a random entry within each group."""
    groups = (torch.arange(batch, device=counts.device) + update_index * batch) % len(counts)
    local = (torch.rand(batch, device=counts.device, generator=generator) * counts[groups]).long()
    return offsets[groups] + local


def train_images(model, corpus, pairs, quads, *, extra_loss=None, learning_rate=None, min_rate=None, steps=None,
                 extra_target_loss=None, target_interval=8, target_batch=2, code_cache=None,
                 translation_radius=0, latent_weight=1.0, target_sampling='uniform', denoiser_only=False, background_noise_probability=0.0, background_noise_strength=.1, background_noise_diverse=False):
    steps = IMAGE_STEPS if steps is None else steps
    learning_rate = IMAGE_LR if learning_rate is None else learning_rate
    min_rate = IMAGE_MIN_LR if min_rate is None else min_rate
    model.requires_grad_(False).eval()
    if denoiser_only:
        denoiser = next(module for module in model.image_encoder if hasattr(module, 'denoise_down'))
        denoiser.requires_grad_(True).train()
    else:
        model.image_encoder.requires_grad_(True).train()
    if extra_target_loss:
        images, targets, host_fields = cache_image_targets(model, corpus, pairs, quads, retain_fields=True, code_cache=code_cache)
    else:
        images, targets = cache_image_targets(model, corpus, pairs, quads, code_cache=code_cache)
    parameters = [p for p in model.image_encoder.parameters() if p.requires_grad]
    for name in ('image_feedback', 'latent_view_feedback', 'pre_view_voxel'):
        if hasattr(model, name) and not denoiser_only:
            module = getattr(model, name).requires_grad_(True).train()
            parameters.extend(module.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=min_rate)
    generator = torch.Generator(device='cuda').manual_seed(SEED)
    augmentation_generator = torch.Generator(device='cuda').manual_seed(SEED + 1)
    if target_sampling == 'balanced':
        target_generator = torch.Generator(device='cuda').manual_seed(SEED + 2)
        counts = torch.tensor([len(corpus), len(pairs), len(quads)], device='cuda')
        offsets = counts.cumsum(0) - counts
    background = torch.tensor(BACKGROUND, device='cuda')
    matte = quantize(background)
    history = []
    torch.cuda.synchronize()
    started = perf_counter()
    for step in range(1, steps + 1):
        ids = torch.randint(len(images), (32,), device='cuda', generator=generator)
        if extra_target_loss and step % target_interval == 0 and target_sampling == 'balanced':
            ids[:target_batch] = balanced_target_ids(counts, offsets, step//target_interval-1,
                                                    target_batch, target_generator)
        pixels = images[ids]
        rgb = torch.where((pixels == matte).all(-1, keepdim=True), background, pixels.float().div(255))
        optimizer.zero_grad(set_to_none=True)
        source = rgb
        if translation_radius:
            shifts = torch.randint(-translation_radius, translation_radius + 1, (len(rgb), 2),
                                   device=rgb.device, generator=augmentation_generator)
            source = translate_images(rgb, shifts, background)
        if background_noise_probability:
            source = noisy_background(source, background, matte, background_noise_probability,
                                      background_noise_strength, augmentation_generator, diverse=background_noise_diverse)
        code = model.image_code(source)
        indices = ids if targets.is_cuda else ids.cpu()
        expected_codes = targets[indices].to(code.device)
        latent_loss = F.mse_loss(code, expected_codes)
        detail = None
        if extra_loss:
            if background_noise_probability:
                detail = extra_loss(model, code, rgb, step, feedback_source=source)
            else:
                detail = extra_loss(model, code, rgb, step)
        loss = latent_weight * latent_loss
        if detail is not None:
            loss = loss + detail
        target_detail = None
        if extra_target_loss and step % target_interval == 0:
            selected = ids[:target_batch].tolist()
            scene = torch.zeros(len(selected), 64**3, 4, device='cuda')
            for dest, index in zip(scene, selected, strict=True):
                cells, rgba = host_fields[index]
                dest[cells.to(device='cuda', dtype=torch.long)] = rgba.to(device='cuda', dtype=torch.float32)
            scene = scene.view(-1, 64, 64, 64, 4)
            target_detail = extra_target_loss(model, code[:target_batch], scene, source=(source if background_noise_probability else rgb)[:target_batch])
            loss = loss + target_detail
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 1000 == 0 or step == steps:
            row = dict(step=step, latent_mse=latent_loss.item())
            if detail is not None:
                row['visible_color_loss'] = detail.item()
            if target_detail is not None:
                row['image_voxel_loss'] = target_detail.item()
            history.append(row)
            print('Image', history[-1], flush=True)
    torch.cuda.synchronize()
    return history, perf_counter() - started


@torch.inference_mode()
def evaluate(model, corpus, out):
    iou = import_module('000118').iou
    held = [(name, obj) for group, name, obj in cohorts(training.ROOT, corpus.base) if group == 'unseen']
    names = [name for name, obj in held]
    targets = [surface_field(obj, 64, samples=640000, seed=731565).cuda() for name, obj in held]
    scores = {}
    samples = []

    def save(rgb, path):
        Image.fromarray(quantize(rgb).flip(0).cpu().numpy()).save(out / path, lossless=True, exact=True)

    def compare(group, name, target, rgb, masks):
        index = len(samples)
        input_file = f'input-{index}.webp'
        save(rgb[0], input_file)
        bg = rgb.new_tensor(BACKGROUND)
        pixels = quantize(rgb)
        rgb = torch.where((pixels == quantize(bg)).all(-1, keepdim=True), bg, pixels.float() / 255)
        samples.append(dict(name=name, group=group, file=input_file))
        scene = target[None]
        occupied = scene[..., 3] >= .5
        outputs = {'Image': model.image_field(rgb), 'Field': model.decode(model.encode(scene))}
        view_feedback = next((layer for layer in model.image_encoder[0]
                              if hasattr(layer, 'view_head')), None) if isinstance(model.image_encoder[0], torch.nn.Sequential) else None
        generated_maps = {}
        if view_feedback is not None:
            generated_maps['Before latent'] = view_feedback.views.reshape(-1, 4, 16, 16)
        if hasattr(model, 'latent_view_feedback'):
            generated_maps['After latent'] = model.latent_view_feedback.views[0]
        if generated_maps:
            targets_rgb, targets_alpha = [], []
            from daytime_variants import VIEW_CAMERAS
            count = max(len(maps) for maps in generated_maps.values())
            for camera in VIEW_CAMERAS[:count]:
                view_rgb, view_alpha = render_field(scene, *camera, side=16, steps=32, return_alpha=True)
                targets_rgb.append(view_rgb[0])
                targets_alpha.append(view_alpha[0])
            reference_rgb = torch.stack(targets_rgb)
            reference_alpha = torch.stack(targets_alpha)
            sample = samples[-1]
            sample['view_feedback'] = {}
            for label, maps in generated_maps.items():
                predicted = maps.permute(0,2,3,1)
                target_rgb, target_alpha = reference_rgb[:len(predicted)], reference_alpha[:len(predicted)]
                result = dict(rgb_mae=float((predicted[..., :3]-target_rgb).abs().mean()),
                              silhouette_iou=float(iou(predicted[..., 3]>=.5, target_alpha>=.5).mean()))
                if len([item for item in samples if item['group']==group]) == 1:
                    rows = [target_rgb, predicted[..., :3],
                            target_alpha[..., None].expand(-1, -1, -1, 3),
                            predicted[..., 3:].expand(-1, -1, -1, 3)]
                    mosaic = torch.cat([torch.cat(list(row), dim=1) for row in reversed(rows)], dim=0)
                    result['file'] = f'Generated-{label.split()[0]}-views-{index}.webp'
                    save(mosaic, result['file'])
                sample['view_feedback'][label] = result
        metrics = {}
        for method, field in outputs.items():
            silhouettes = []
            for camera, mask in zip(NOVEL, masks, strict=True):
                _, opacity = render_field(field, *camera, side=64, return_alpha=True)
                silhouettes.append(float(iou(opacity >= .5, mask >= .5)[0]))
            predicted = field[..., 3] >= .5
            intersection = (predicted & occupied).sum()
            metrics[method] = dict(voxel_iou=float(iou(predicted, occupied)[0]),
                                   voxel_precision=float(intersection / predicted.sum().clamp_min(1)),
                                   voxel_recall=float(intersection / occupied.sum().clamp_min(1)),
                                   silhouette_iou=mean(silhouettes))
        scores.setdefault(group, {})[name] = metrics
        for angle, camera in enumerate((ISO, NOVEL[0])):
            for method, field in {'Target': scene, **outputs}.items():
                save(render_field(field, *camera, side=128)[0], f'{method}-{index}-{angle}.webp')

    def composed(group, name, target):
        rgb = render_field(target[None], *ISO, side=64)
        masks = [render_field(target[None], *camera, side=64, return_alpha=True)[1][0] for camera in NOVEL]
        compare(group, name, target, rgb, masks)

    for (name, obj), target in zip(held, targets, strict=True):
        rgb, _ = target_images(obj, 64, (ISO,))
        _, masks = target_images(obj, 64, NOVEL)
        compare('Singles', name, target, rgb.cuda(), masks.cuda())
    for i, name in enumerate(names):
        partner = (i + 1) % len(names)
        pair = fields.compose(fields.sparse(targets[i]), fields.sparse(targets[partner]), i * 2.39996)
        composed('Pairs', f'{name} + {names[partner]}', pair)
    for name_group, name, target in scenes.unseen_quads(names, targets):
        composed(name_group, name, target)
    return scores, samples


def render_asset(folder, stem):
    for suffix in ('.webp', '.png'):
        path = folder / (stem + suffix)
        if path.is_file():
            return path
    return None


def rendered_color_scores(folder, samples, method):
    """Mean relative chroma and RGB error on colorful, overlapping foreground pixels."""
    ratios, errors = [], []
    for index in range(len(samples)):
        for view in (0, 1):
            target_path = render_asset(folder, f'Target-{index}-{view}')
            prediction_path = render_asset(folder, f'{method}-{index}-{view}')
            if target_path is None or prediction_path is None:
                return None
            target = np.asarray(Image.open(target_path).convert('RGB'), dtype=np.float32)
            prediction = np.asarray(Image.open(prediction_path).convert('RGB'), dtype=np.float32)
            target_chroma = np.ptp(target, axis=-1)
            predicted_chroma = np.ptp(prediction, axis=-1)
            background = np.array([17, 19, 26])
            visible = ((target_chroma > 30) & (np.abs(target - background).max(axis=-1) > 25)
                       & (np.abs(prediction - background).max(axis=-1) > 25))
            if visible.any():
                ratios.append(float(predicted_chroma[visible].mean() / target_chroma[visible].mean()))
                errors.append(float(np.abs(prediction[visible] - target[visible]).mean() / 255))
    return (mean(ratios), mean(errors)) if ratios else None


def embed_report_images(page, folder):
    """Make generated reports viewable even when opened without filesystem access."""
    def replace(match):
        relative = match.group(2)
        path = folder / relative
        if path.suffix not in ('.webp', '.png') or not path.is_file():
            return match.group(0)
        mime = 'image/webp' if path.suffix == '.webp' else 'image/png'
        encoded = base64.b64encode(path.read_bytes()).decode('ascii')
        return (f'{match.group(1)} data-report-asset="{relative}" '
                f'src="data:{mime};base64,{encoded}"')

    return re.sub(r'(<img\b[^>]*?)\s+src="([^"]+)"', replace, page)

def report(out, number, record, scores, samples, state):
    architecture = architecture_html(out, state, samples)
    baseline_number = record.get('baseline') or {123: 122, 124: 122, 125: 123, 126: 125, 127: 125, 128: 127, 129: 128, 130: 128, 131: 128, 133: 131, 134: 131, 135: 122, 136: 135}.get(number)
    baseline = training.read(out.parent / str(baseline_number) / 'voxel-scores.json') if baseline_number else None
    baseline_folder = out.parent / str(baseline_number) if baseline_number else None
    baseline_examples = {}
    if baseline_folder and (baseline_folder / 'examples.json').is_file():
        baseline_examples = {(sample['group'], sample['name']): i for i, sample in
                             enumerate(training.read(baseline_folder / 'examples.json'))}
    viewer_link = record.get('viewer') == 'experimental'

    def group_scores(entries):
        return [mean(example[method][metric] for example in entries.values())
                for metric in ('voxel_iou', 'silhouette_iou') for method in ('Image', 'Field')]

    rows = []
    for group, entries in scores.items():
        values = group_scores(entries)
        if baseline:
            assert entries.keys() == baseline[group].keys()
            cells = ''.join(f'<td>{old:.1%} → {value:.1%}<br>({(value - old) * 100:+.1f} pp)</td>'
                            for value, old in zip(values, group_scores(baseline[group]), strict=True))
        else:
            cells = ''.join(f'<td>{value:.1%}</td>' for value in values)
        rows.append(f'<tr><th scope="row">{group}</th>{cells}</tr>')
    precision_report = ''
    if all('voxel_precision' in result for entries in scores.values() for example in entries.values()
           for result in example.values()):
        precision_rows = []
        for group, entries in scores.items():
            cells = []
            for method in ('Image', 'Field'):
                for metric in ('voxel_precision', 'voxel_recall'):
                    value = mean(example[method][metric] for example in entries.values())
                    old_entries = baseline[group] if baseline else {}
                    if old_entries and all(metric in example[method] for example in old_entries.values()):
                        old = mean(example[method][metric] for example in old_entries.values())
                        cells.append(f'<td>{old:.1%} → {value:.1%}</td>')
                    else:
                        cells.append(f'<td>{value:.1%}</td>')
            precision_rows.append(f'<tr><th scope="row">{group}</th>{"".join(cells)}</tr>')
        precision_report = ('<h2>Voxel precision and recall</h2><p>Macro-averaged occupied-cell precision and recall '
                            'at the same 0.5 opacity threshold.</p><table><tr><th>Group</th><th>Image precision</th>'
                            '<th>Image recall</th><th>Voxel precision</th><th>Voxel recall</th></tr>'
                            + ''.join(precision_rows) + '</table>')
    def image_cell(path, label):
        if path is None:
            return '<td>Image unavailable</td>'
        prefix = '' if path.parent == out else f'../{path.parent.name}/'
        return (f'<td><img loading="lazy" src="{prefix}{escape(path.name)}" alt="{label}" '
                "onerror=\"this.replaceWith(document.createTextNode('Image unavailable'))\"></td>")

    renders = []
    for group in scores:
        headers = '<th>Object and view</th><th>RGB input</th><th>Voxel target</th>'
        for title in ('Decoded from RGB', 'Decoded from full voxels'):
            if baseline_number:
                headers += f'<th>{baseline_number} · {title}</th><th>{number} · {title}</th>'
            else:
                headers += f'<th>{title}</th>'
        table_class = 'views comparison' if baseline_number else 'views'
        renders.append(f'<h2>{group}</h2><div class="scroll"><table class="{table_class}"><tr>{headers}</tr>')
        for i, sample in enumerate(samples):
            if sample['group'] != group:
                continue
            name = escape(sample['name'])
            baseline_index = baseline_examples.get((sample['group'], sample['name']))
            for angle, view in enumerate(('Isometric', 'Novel')):
                renders.append(f'<tr><th scope="row">{name}<br>{view}</th>')
                if angle == 0:
                    link = f'<a href="../../model-viewer/index.html?example={i}">Try in viewer</a>' if viewer_link else ''
                    renders.append(f'<td rowspan="2"><img loading="lazy" src="{sample["file"]}" alt="Input for {name}">{link}</td>')
                renders.append(image_cell(render_asset(out, f'Target-{i}-{angle}'), f'Target for {name}'))
                for method in ('Image', 'Field'):
                    if baseline_number:
                        path = (render_asset(baseline_folder, f'{method}-{baseline_index}-{angle}')
                                if baseline_index is not None else None)
                        renders.append(image_cell(path, f'{baseline_number} {method} for {name}'))
                    renders.append(image_cell(render_asset(out, f'{method}-{i}-{angle}'), f'{number} {method} for {name}'))
                renders.append('</tr>')
        renders.append('</table></div>')
    viewer = '<a href="../../model-viewer/index.html">Viewer</a> · ' if viewer_link else ''
    comparison = (f' Scores show <a href="../{baseline_number}/index.html">experiment {baseline_number}</a> followed by experiment {number}, with changes in percentage points. Reconstructions are paired below using the same scenes and views.'
                  if baseline else '')
    color_report = ''
    color_candidates = {126: (125, 126), 127: (125, 127), 128: (125, 127, 128)}.get(number)
    if number in (129, 130, 131):
        color_candidates = range(128, number + 1)
    if number in (133, 134):
        color_candidates = [131, *range(133, number + 1)]
    if not color_candidates and baseline_number:
        color_candidates = (baseline_number, number)
    if color_candidates:
        color_rows = []
        for candidate in color_candidates:
            metrics = [rendered_color_scores(out.parent / str(candidate), samples, method) for method in ('Image', 'Field')]
            if all(value is not None for value in metrics):
                color_rows.append(f'<tr><th scope="row">{candidate}</th>' +
                                  ''.join(f'<td>{value:.1%}</td>' for route in metrics for value in route) + '</tr>')
        if color_rows:
            color_report = ('<h2>Rendered color detail</h2><p>Relative RGB channel spread and mean absolute RGB error on colorful pixels visible '
                            'in both the reconstruction and target, across the same held-out views. '
                            'A value near 100% indicates similar chroma.</p>'
                            '<table><tr><th>Experiment</th><th>Image chroma</th><th>Image RGB error ↓</th>'
                            '<th>Voxel chroma</th><th>Voxel RGB error ↓</th></tr>'
                            + ''.join(color_rows) + '</table>')
    generated_views = [sample for sample in samples if 'view_feedback' in sample]
    view_report = ''
    if generated_views:
        sections = []
        for label in generated_views[0]['view_feedback']:
            summary = {metric:mean(sample['view_feedback'][label][metric] for sample in generated_views)
                       for metric in ('rgb_mae', 'silhouette_iou')}
            mosaics = ''.join(
                f'<figure><img style="max-width:288px;image-rendering:pixelated" src="{sample["view_feedback"][label]["file"]}" '
                f'alt="Orthogonal view comparison"><figcaption>{escape(sample["name"])}</figcaption></figure>'
                for sample in generated_views if 'file' in sample['view_feedback'][label])
            sections.append(f'<h3>{escape(label)}</h3><p>Held-out silhouette IoU {summary["silhouette_iou"]:.1%}, '
                            f'RGB MAE {summary["rgb_mae"]:.1%}.</p>'
                            '<div style="display:flex;flex-wrap:wrap;gap:1rem">'+mosaics+'</div>')
        view_report = ('<h2>Generated orthogonal RGBA views</h2><p>Three 16px views. Rows show target RGB, generated RGB, '
                       'target opacity and generated opacity.</p>'+''.join(sections))
    color_supervision = f'<p>{escape(record["color_supervision"])}</p>' if record.get('color_supervision') else ''
    trace_link = (' · <a href="../128/detail-trace.html">Layer detail trace</a>'
                  if number in (125, 127, 128) and (out.parent / '128/detail-trace.html').is_file() else '')
    if number in (129, 130, 131, 133, 134):
        trace_link = ' · <a href="detail-trace.html">Layer detail trace</a>'
    script = f'{number:06}.py' if isinstance(number, int) else 'rolling_experiment.py'
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{number} · Image and voxel reconstruction</title>
<style>body{{background:#f1f1f1}}main{{max-width:1024px;margin:auto}}
td,th{{text-align:left;padding:.35rem}}.scroll{{overflow:auto}}.views{{width:100%;table-layout:fixed;min-width:650px}}.views.comparison{{min-width:950px}}
img{{width:100%}}
{ARCHITECTURE_CSS}</style>
<main><h1>{number} · Image and voxel reconstruction</h1>
<p><a href="../../{script}">Training script</a> · {viewer}<a href="voxel-scores.json">Per-scene scores</a>{trace_link}</p>
{architecture}
<p>The voxel autoencoder trained for {record['field_steps']:,} steps on {record['training_entries']:,} fields.
The image encoder then trained for {record['image_steps']:,} steps to predict the voxel encoder's
{record['latent_dim']:,}-value codes. The trained voxel decoder stayed frozen during this stage.
Training images are canonical mesh renders for singles and canonical voxel renders for compositions.</p>
{color_supervision}
<p>Starting learning rates: voxel {record['field_rates']['field']:.6g}, image {record['image_lr']:.6g}. Cosine minima: {record['field_rates']['field_min']:.6g} and {record['image_min_lr']:.6g}.</p>
<h2>Unseen geometry</h2>
<p>Both routes decode the same 64³ output grid. Each group contains eight inputs. Voxel IoU uses
opacity ≥ 0.5. Silhouette IoU averages three novel output views.{comparison}</p>
<table><tr><th>Group</th><th>Image voxel IoU ↑</th><th>Field voxel IoU ↑</th>
<th>Image silhouette IoU ↑</th><th>Field silhouette IoU ↑</th></tr>{''.join(rows)}</table>
{color_report}
{view_report}
{precision_report}
{''.join(renders)}</main></html>'''
    pending = out / 'index.pending'
    pending.write_text(embed_report_images(page, out), encoding='utf-8')
    pending.replace(out / 'index.html')


def main(*, number=NUMBER, dim=LATENT_DIM, model_factory=build_model, encoder_kind=None,
         host_cache=False, extra_field_loss=None, extra_image_loss=None, color_supervision=None,
         learning_rate_scale=1.0, record_extra=None, field_steps_override=None, image_steps_override=None,
         extra_image_target_loss=None, image_target_interval=8, image_target_batch=2,
         image_translation_radius=0, image_latent_weight=1.0, field_image_code_mix=0.0,
         image_target_sampling='uniform', field_encoder_frozen=False, image_denoiser_only=False,
         image_background_noise_probability=0.0, image_background_noise_strength=.1, image_background_noise_diverse=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initialize-from', type=int, help='Warm-start both stages from a full checkpoint')
    reports = parser.add_mutually_exclusive_group()
    reports.add_argument('--report-only', action='store_true', help='Reevaluate held-out scenes and export the viewer')
    reports.add_argument('--html-only', action='store_true', help='Rebuild HTML and weight maps from saved results')
    args = parser.parse_args()
    if (args.report_only or args.html_only) and args.initialize_from:
        parser.error('--initialize-from applies during training')
    out = training.DATA / str(number)
    checkpoint = out / 'runs/latent/training.pt'
    if args.html_only:
        record = training.read(out / 'provenance.json')
        assert training.digest(checkpoint) == record['checkpoint_sha256']
        state = torch.load(checkpoint, mmap=True, weights_only=True, map_location='cpu')['state']
        report(out, number, record, training.read(out / 'voxel-scores.json'),
               training.read(out / 'examples.json'), state)
        return
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    corpus, _, dataset, _ = scenes.data.expanded_corpus()
    pairs = fields.pairing(corpus.specs)
    quads = scenes.groups_of_four(pairs, round((len(corpus) + len(pairs)) / 3))
    total = len(corpus) + len(pairs) + len(quads)
    field_steps = round(fields.STEPS * total / (len(corpus) + len(pairs)))
    reference = training.read(training.DATA / '121/provenance.json')
    dataset_hash = training.digest(dataset)
    assert dataset_hash == reference['dataset_sha256']
    assert total == reference['total_entries'] and field_steps == reference['field_steps']
    field_steps = field_steps if field_steps_override is None else field_steps_override
    image_steps = IMAGE_STEPS if image_steps_override is None else image_steps_override
    assert field_steps >= 0 and image_steps > 0
    if field_steps == 0:
        if not record_extra or not record_extra.get('parent_experiment'):
            parser.error('A frozen field stage requires a compatible parent experiment')
    field_rates = {key: value * learning_rate_scale for key, value in reference['learning_rates'].items()}
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision('high')
    model = model_factory(dim)

    def load(path):
        return torch.load(path, mmap=True, weights_only=True, map_location='cpu')

    if args.report_only:
        saved = load(checkpoint)
        record = saved['record']
        model.load_state_dict(saved['state'], strict=True)
        model.cuda()
    else:
        record = dict(experiment=number, initialization='random', latent_dim=dim,
                      dataset_sha256=dataset_hash, training_entries=total, field_steps=field_steps,
                      image_steps=image_steps, field_rates=field_rates,
                      image_lr=IMAGE_LR * learning_rate_scale, image_min_lr=IMAGE_MIN_LR * learning_rate_scale)
        if record_extra:
            record.update(record_extra)
        intermediate = checkpoint.with_name('field-stage.pt')
        if intermediate.exists():
            stage = load(intermediate)
            if args.initialize_from is not None and args.initialize_from != stage['record'].get('parent_experiment'):
                parser.error('Saved field stage belongs to a different initialization')
            record = stage['record']
            field_history = stage['field_history']
            model.load_state_dict(stage['state'], strict=True)
            model.cuda()
        else:
            if args.initialize_from:
                parent = training.DATA / str(args.initialize_from)
                parent_info = training.read(parent / 'provenance.json')
                parent_checkpoint = parent / parent_info['checkpoint']
                assert training.digest(parent_checkpoint) == parent_info['checkpoint_sha256']
                model.load_state_dict(load(parent_checkpoint)['state'], strict=True)
                record.update(initialization='full_pipeline', parent_experiment=args.initialize_from)
            model.cuda()
            model.image_encoder.requires_grad_(False)
            if field_encoder_frozen:
                model.field_stem.requires_grad_(False)
                model.field_encoder.requires_grad_(False)
            if host_cache:
                if not field_image_code_mix:
                    model.image_encoder.cpu()
                record['field_cache'] = 'host'
            if color_supervision:
                record['color_supervision'] = color_supervision
            if encoder_kind:
                record['encoder'] = encoder_kind
            if field_steps:
                print(f'Voxel stage · {field_steps:,} steps · {dim:,} latent values', flush=True)
                field_history, record['field_training_seconds'] = scenes.fit(
                    model, corpus, pairs, quads, field_steps, field_rates,
                    encode=model.encode if encoder_kind else None, host_cache=host_cache,
                    extra_loss=extra_field_loss, image_code_mix=field_image_code_mix)
            else:
                print('Voxel stage · retaining the compatible parent weights unchanged', flush=True)
                field_history, record['field_training_seconds'] = [], 0.0
            save_checkpoint(intermediate, state=model.state_dict(), record=record, field_history=field_history)
        print(f'Image stage · {record["image_steps"]:,} steps', flush=True)
        model.image_encoder.cuda()
        code_cache = checkpoint.parent/'image-latent-cache.bin' if dim>=32768 else None
        try:
            image_history, record['image_training_seconds'] = train_images(
                model, corpus, pairs, quads, extra_loss=extra_image_loss,
                learning_rate=record['image_lr'], min_rate=record['image_min_lr'], steps=record['image_steps'],
                extra_target_loss=extra_image_target_loss, target_interval=image_target_interval,
                target_batch=image_target_batch, code_cache=code_cache,
                translation_radius=image_translation_radius, latent_weight=image_latent_weight,
                target_sampling=image_target_sampling, denoiser_only=image_denoiser_only,
                background_noise_probability=image_background_noise_probability,
                background_noise_strength=image_background_noise_strength, background_noise_diverse=image_background_noise_diverse)
        finally:
            if code_cache is not None:
                code_cache.unlink(missing_ok=True)
        frozen = load(intermediate)['state']
        for name, parameter in model.state_dict().items():
            if image_denoiser_only:
                trainable = name.startswith('image_encoder.') and '.denoise_' in name
            else:
                trainable = name.startswith(('image_encoder.', 'image_feedback.', 'latent_view_feedback.', 'pre_view_voxel.'))
            if not trainable:
                assert torch.equal(parameter.cpu(), frozen[name]), name
        save_checkpoint(checkpoint, state=model.state_dict(), record=record, field_history=field_history,
                        image_history=image_history)
        intermediate.unlink()
    print('Evaluating the full checkpoint on held-out image and voxel inputs', flush=True)
    scores, samples = evaluate(model.eval(), corpus, out)
    fields.write_json(out / 'voxel-scores.json', scores)
    fields.write_json(out / 'examples.json', samples)
    generated_views = [sample['view_feedback'] for sample in samples if 'view_feedback' in sample]
    if generated_views:
        record['generated_view_metrics'] = {
            label:{metric:mean(row[label][metric] for row in generated_views)
                   for metric in ('rgb_mae', 'silhouette_iou')} for label in generated_views[0]}
    record.update(checkpoint=str(checkpoint.relative_to(out)), checkpoint_sha256=training.digest(checkpoint),
                  parameters=sum(p.numel() for p in model.parameters()))
    if not encoder_kind:
        record['viewer'] = 'experimental'
    fields.write_json(out / 'provenance.json', record)
    state = model.state_dict()
    report(out, number, record, scores, samples, state)
    if not encoder_kind:
        export_state(state, dict(image_field='latent101', image_only=True, image_side=64, field_side=64,
                                latent_dim=dim), checkpoint, number)
    print('Report written', out / 'index.html', flush=True)


if __name__ == '__main__':
    main()
