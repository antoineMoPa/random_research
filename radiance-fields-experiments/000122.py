"""Train and export both stages of the composed-scene image-to-voxel pipeline."""
import argparse
from html import escape
from importlib import import_module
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
def cache_image_targets(model, corpus, pairs, quads):
    sparse_fields, originals = fields.cache_inputs(corpus, pairs)
    total = len(sparse_fields) + len(quads)
    codes = torch.empty(total, model.field_encoder[-1].normalized_shape[0], device='cuda')
    images = torch.empty(total, 64, 64, 3, dtype=torch.uint8, device='cuda')
    images[:len(corpus)] = quantize(originals)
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
        target = target.view(-1, 64, 64, 64, 4)
        codes[start:stop] = model.encode(target)
        first_scene = max(0, len(corpus) - start)
        if first_scene < len(target):
            images[start + first_scene:stop] = quantize(render_field(target[first_scene:], *ISO, side=64))
        if start % 2048 == 0 or stop == total:
            print(f'Cached {stop:,}/{total:,} image and latent targets', flush=True)
    return images, codes


def train_images(model, corpus, pairs, quads):
    model.requires_grad_(False).eval()
    model.image_encoder.requires_grad_(True)
    images, targets = cache_image_targets(model, corpus, pairs, quads)
    optimizer = torch.optim.AdamW(model.image_encoder.parameters(), lr=IMAGE_LR, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, IMAGE_STEPS, eta_min=IMAGE_MIN_LR)
    generator = torch.Generator(device='cuda').manual_seed(SEED)
    background = torch.tensor(BACKGROUND, device='cuda')
    matte = quantize(background)
    history = []
    torch.cuda.synchronize()
    started = perf_counter()
    for step in range(1, IMAGE_STEPS + 1):
        ids = torch.randint(len(images), (32,), device='cuda', generator=generator)
        pixels = images[ids]
        rgb = torch.where((pixels == matte).all(-1, keepdim=True), background, pixels.float().div(255))
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model.image_code(rgb), targets[ids])
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 1000 == 0 or step == IMAGE_STEPS:
            history.append(dict(step=step, latent_mse=loss.item()))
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
        Image.fromarray(quantize(rgb).flip(0).cpu().numpy()).save(out / path)

    def compare(group, name, target, rgb, masks):
        index = len(samples)
        input_png = f'input-{index}.png'
        save(rgb[0], input_png)
        bg = rgb.new_tensor(BACKGROUND)
        pixels = quantize(rgb)
        rgb = torch.where((pixels == quantize(bg)).all(-1, keepdim=True), bg, pixels.float() / 255)
        samples.append(dict(name=name, group=group, file=input_png))
        scene = target[None]
        occupied = scene[..., 3] >= .5
        outputs = {'Image': model.decode(model.image_code(rgb)), 'Field': model.decode(model.encode(scene))}
        metrics = {}
        for method, field in outputs.items():
            silhouettes = []
            for camera, mask in zip(NOVEL, masks, strict=True):
                _, opacity = render_field(field, *camera, side=64, return_alpha=True)
                silhouettes.append(float(iou(opacity >= .5, mask >= .5)[0]))
            metrics[method] = dict(voxel_iou=float(iou(field[..., 3] >= .5, occupied)[0]),
                                   silhouette_iou=mean(silhouettes))
        scores.setdefault(group, {})[name] = metrics
        for angle, camera in enumerate((ISO, NOVEL[0])):
            for method, field in {'Target': scene, **outputs}.items():
                save(render_field(field, *camera, side=128)[0], f'{method}-{index}-{angle}.png')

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


def rendered_chroma_ratio(folder, samples, method):
    """Mean relative RGB channel spread on colorful, overlapping foreground pixels."""
    ratios = []
    for index in range(len(samples)):
        for view in (0, 1):
            target_path = folder / f'Target-{index}-{view}.png'
            prediction_path = folder / f'{method}-{index}-{view}.png'
            if not target_path.is_file() or not prediction_path.is_file():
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
    return mean(ratios) if ratios else None


def report(out, number, record, scores, samples, state):
    architecture = architecture_html(out, state, samples)
    baseline_number = {123: 122, 124: 122, 125: 123, 126: 125}.get(number)
    baseline = training.read(out.parent / str(baseline_number) / 'voxel-scores.json') if baseline_number else None
    viewer_link = record.get('viewer') == 'experimental'

    def group_scores(entries):
        return [mean(example[method][metric] for example in entries.values())
                for metric in ('voxel_iou', 'silhouette_iou') for method in ('Image', 'Field')]

    rows = []
    for group, entries in scores.items():
        values = group_scores(entries)
        if baseline:
            assert entries.keys() == baseline[group].keys()
            cells = ''.join(f'<td>{value:.1%} ({(value - old) * 100:+.1f} pp)</td>'
                            for value, old in zip(values, group_scores(baseline[group]), strict=True))
        else:
            cells = ''.join(f'<td>{value:.1%}</td>' for value in values)
        rows.append(f'<tr><th scope="row">{group}</th>{cells}</tr>')
    renders = []
    for group in scores:
        renders.append(f'<h2>{group}</h2><div class="scroll"><table class="views"><tr><th>Object and view</th>'
                       '<th>RGB input</th><th>Voxel target</th><th>Decoded from RGB</th>'
                       '<th>Decoded from full voxels</th></tr>')
        for i, sample in enumerate(samples):
            if sample['group'] != group:
                continue
            name = escape(sample['name'])
            for angle, view in enumerate(('Isometric', 'Novel')):
                renders.append(f'<tr><th scope="row">{name}<br>{view}</th>')
                if angle == 0:
                    link = f'<a href="../../model-viewer/index.html?example={i}">Try in viewer</a>' if viewer_link else ''
                    renders.append(f'<td rowspan="2"><img src="{sample["file"]}" alt="Input for {name}">{link}</td>')
                renders.extend(f'<td><img src="{method}-{i}-{angle}.png" alt="{method} for {name}"></td>'
                               for method in ('Target', 'Image', 'Field'))
                renders.append('</tr>')
        renders.append('</table></div>')
    viewer = '<a href="../../model-viewer/index.html">Viewer</a> · ' if viewer_link else ''
    comparison = (f' Changes are in percentage points relative to <a href="../{baseline_number}/index.html">experiment {baseline_number}</a>.'
                  if baseline else '')
    color_report = ''
    if number == 126:
        color_rows = []
        for candidate in (125, 126):
            ratios = [rendered_chroma_ratio(out.parent / str(candidate), samples, method) for method in ('Image', 'Field')]
            if all(value is not None for value in ratios):
                color_rows.append(f'<tr><th scope="row">{candidate}</th>' + ''.join(f'<td>{ratio:.1%}</td>' for ratio in ratios) + '</tr>')
        if color_rows:
            color_report = ('<h2>Rendered color contrast</h2><p>Mean relative RGB channel spread on colorful pixels visible '
                            'in both the reconstruction and target, across the same held-out views. '
                            'A value near 100% indicates similar chroma.</p>'
                            '<table><tr><th>Experiment</th><th>Image → voxel</th><th>Voxel → voxel</th></tr>'
                            + ''.join(color_rows) + '</table>')
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{number} · Image and voxel reconstruction</title>
<style>body{{background:#f1f1f1}}main{{max-width:1024px;margin:auto}}
td,th{{text-align:left;padding:.35rem}}.scroll{{overflow:auto}}.views{{width:100%;table-layout:fixed;min-width:650px}}
img{{width:100%}}
{ARCHITECTURE_CSS}</style>
<main><h1>{number} · Image and voxel reconstruction</h1>
<p><a href="../../{number:06}.py">Training script</a> · {viewer}<a href="voxel-scores.json">Per-scene scores</a></p>
{architecture}
<p>The voxel autoencoder trained for {record['field_steps']:,} steps on {record['training_entries']:,} fields.
The image encoder then trained for {record['image_steps']:,} steps to predict the voxel encoder's
{record['latent_dim']:,}-value codes. The trained voxel decoder stayed frozen during this stage.
Training images are canonical mesh renders for singles and canonical voxel renders for compositions.</p>
<h2>Unseen geometry</h2>
<p>Both routes decode the same 64³ output grid. Each group contains eight inputs. Voxel IoU uses
opacity ≥ 0.5. Silhouette IoU averages three novel output views.{comparison}</p>
<table><tr><th>Group</th><th>Image voxel IoU ↑</th><th>Field voxel IoU ↑</th>
<th>Image silhouette IoU ↑</th><th>Field silhouette IoU ↑</th></tr>{''.join(rows)}</table>
{color_report}
{''.join(renders)}</main></html>'''
    pending = out / 'index.pending'
    pending.write_text(page, encoding='utf-8')
    pending.replace(out / 'index.html')


def main(*, number=NUMBER, dim=LATENT_DIM, model_factory=build_model, encoder_kind=None):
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
    field_rates = reference['learning_rates']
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
                      image_steps=IMAGE_STEPS, field_rates=field_rates, image_lr=IMAGE_LR, image_min_lr=IMAGE_MIN_LR)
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
            print(f'Voxel stage · {field_steps:,} steps · {dim:,} latent values', flush=True)
            if encoder_kind:
                record['encoder'] = encoder_kind
            field_history, record['field_training_seconds'] = scenes.fit(
                model, corpus, pairs, quads, field_steps, field_rates,
                encode=model.encode if encoder_kind else None)
            save_checkpoint(intermediate, state=model.state_dict(), record=record, field_history=field_history)
        print(f'Image stage · {IMAGE_STEPS:,} steps', flush=True)
        image_history, record['image_training_seconds'] = train_images(model, corpus, pairs, quads)
        frozen = load(intermediate)['state']
        for name, parameter in model.state_dict().items():
            if not name.startswith('image_encoder.'):
                assert torch.equal(parameter.cpu(), frozen[name]), name
        save_checkpoint(checkpoint, state=model.state_dict(), record=record, field_history=field_history,
                        image_history=image_history)
        intermediate.unlink()
    print('Evaluating the full checkpoint on held-out image and voxel inputs', flush=True)
    scores, samples = evaluate(model.eval(), corpus, out)
    fields.write_json(out / 'voxel-scores.json', scores)
    fields.write_json(out / 'examples.json', samples)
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
