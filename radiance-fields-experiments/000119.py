"""Train a voxel autoencoder from scratch on single objects and overlapping pairs."""
import argparse
from copy import deepcopy
from html import escape
from importlib import import_module
import math
from statistics import mean
from time import perf_counter

from PIL import Image
import torch
from torch.nn import functional as F

data = import_module('000105')
training = data.training
from radiance_cycle.core import BACKGROUND, ISO, render_field
from radiance_cycle.data import surface_field
from radiance_cycle.pose_evaluation import NOVEL, cohorts, target_images
from radiance_cycle.reporting import write_json

NUMBER = 119
BASELINE = 117
OUT = data.DATA / str(NUMBER)
CHECKPOINT = OUT / 'runs/latent/training.pt'
SIDE = 64
VOXELS = SIDE ** 3
MODEL_SEED = 101
PAIR_SEED = 119
PAIR_SCALE = .78
FALLBACK_SCALE = .45
PAIR_COUNT = 8192
STEPS = 34918
BATCH_SIZE = 6
THRESHOLD = .5


def sparse(field):
    flat = field.reshape(-1, 4)
    indices = torch.where(flat[:, 3] > 0)[0]
    return indices.int(), flat[indices].half()


def coordinates(indices):
    return torch.stack((indices // SIDE**2, indices // SIDE % SIDE, indices % SIDE), dim=1)


def scaled_coordinates(indices, scale):
    center = (SIDE - 1) / 2
    return ((coordinates(indices) - center) * scale + center).round().int()


def splat(xyz, rgba):
    """Rasterize shifted surface samples, preserving peak opacity within each object."""
    indices = (xyz[:, 0] * SIDE**2 + xyz[:, 1] * SIDE + xyz[:, 2]).long()
    rgba = rgba.float()
    opacity = rgba[:, 3]
    mass = rgba.new_zeros(VOXELS)
    mass.index_add_(0, indices, opacity)
    rgb = rgba.new_zeros(VOXELS, 3)
    rgb.index_add_(0, indices, rgba[:, :3] * opacity[:, None])
    peak = rgba.new_zeros(VOXELS)
    peak.scatter_reduce_(0, indices, opacity, reduce='amax', include_self=True)
    return rgb / mass.clamp_min(1e-6)[:, None], peak


def compose(first, second, azimuth):
    """Find a placement that makes occupied cells from both objects overlap."""
    device = first[0].device
    direction = torch.tensor([math.cos(azimuth), 0.0, math.sin(azimuth)], device=device) * 12
    indices = (first[0], second[0])
    a, b = [scaled_coordinates(index, PAIR_SCALE) for index in indices]

    def shifts(left, right, limit):
        # Sample occupied cells throughout each field, then find the offset closest to the desired one.
        sa, sb = (xyz[::max(1, len(xyz) // 32)][:32] for xyz in (left, right))
        offsets = sa[:, None] - sb[None, :]
        valid = offsets.abs().amax(dim=-1) <= limit
        cost = (offsets - direction).square().sum(-1).masked_fill(~valid, torch.inf)
        best = cost.flatten().argmin()
        return offsets.flatten(0, 1)[best], valid.any().item()

    offset, valid = shifts(a, b, 14)
    if not valid:
        a, b = [scaled_coordinates(index, FALLBACK_SCALE) for index in indices]
        offset, valid = shifts(a, b, 32)
        assert valid
    start = -torch.div(offset, 2, rounding_mode='floor')
    rgb_a, alpha_a = splat(a + start, first[1])
    rgb_b, alpha_b = splat(b + start + offset, second[1])
    assert ((alpha_a > 0) & (alpha_b > 0)).any(), "Placed objects must share an occupied voxel"
    combined_alpha = 1 - (1 - alpha_a) * (1 - alpha_b)
    color = (rgb_a * alpha_a[:, None] + rgb_b * alpha_b[:, None]) / (alpha_a + alpha_b).clamp_min(1e-6)[:, None]
    field = torch.cat((color, combined_alpha[:, None]), dim=1)
    return field.view(SIDE, SIDE, SIDE, 4)


def pairing(specs):
    subjects = {}
    for index, spec in enumerate(specs):
        name = spec.get('source_object', spec['name']).casefold()
        subjects.setdefault(name, index)
    assert len(subjects) == PAIR_COUNT
    generator = torch.Generator().manual_seed(PAIR_SEED)
    representatives = list(subjects.values())
    shuffled = [representatives[i] for i in torch.randperm(len(representatives), generator=generator).tolist()]
    angles = (torch.rand(len(shuffled), generator=generator) * (2 * math.pi)).tolist()
    return list(zip(shuffled, shuffled[1:] + shuffled[:1], angles, strict=True))


@torch.no_grad()
def cache_inputs(corpus, pairs):
    fields = []
    images = torch.empty((len(corpus), SIDE, SIDE, 3), device='cuda', dtype=torch.float16)
    for start in range(0, len(corpus), 16):
        stop = min(start + 16, len(corpus))
        batch = corpus.batch(range(start, stop), ('field', 'image'))
        images[start:stop] = batch['image'].to('cuda')
        fields.extend(sparse(row) for row in batch['field'].to('cuda'))
        if start % 1024 == 0:
            print(f'Cached {stop:,}/{len(corpus):,} original fields', flush=True)
    for index, (left, right, angle) in enumerate(pairs, start=1):
        fields.append(sparse(compose(fields[left], fields[right], angle)))
        if index % 1024 == 0:
            print(f'Cached {index:,}/{len(pairs):,} overlapping scenes', flush=True)
    return fields, images


def shuffled_indices(count, draws, generator):
    passes = (draws + count - 1) // count
    return torch.cat([torch.randperm(count, generator=generator) for _ in range(passes)])[:draws]


def fit(model, corpus, pairs, rates):
    fields, images = cache_inputs(corpus, pairs)
    generator = torch.Generator().manual_seed(PAIR_SEED)
    half_batch = BATCH_SIZE // 2
    singles = shuffled_indices(len(corpus), STEPS * half_batch, generator).view(-1, half_batch)
    scenes = shuffled_indices(len(pairs), STEPS * half_batch, generator).view(-1, half_batch) + len(corpus)
    batches = ((original, composed) for original, composed in zip(singles.tolist(), scenes.tolist(), strict=True))
    return train_batches(model, fields, images, batches, STEPS, rates)


def train_batches(model, fields, images, batches, steps, rates, *, encode=None, extra_loss=None,
                  image_code_mix=0.0):
    if encode is None:
        def encode(target):
            return model.field_encoder(model.projections(target).half().float())

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=rates['field'], fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=rates['field_min'])
    history = []
    torch.cuda.synchronize()
    started = perf_counter()
    for step, (original, composed) in enumerate(batches, 1):
        target = torch.zeros((BATCH_SIZE, VOXELS, 4), device='cuda')
        for dest, index in zip(target, original + composed, strict=True):
            cell_ids, rgba = fields[index]
            dest[cell_ids.to(device='cuda', dtype=torch.long)] = rgba.to(device='cuda', dtype=torch.float32)
        target = target.view(BATCH_SIZE, SIDE, SIDE, SIDE, 4)
        optimizer.zero_grad(set_to_none=True)
        reference = None
        if image_code_mix and step % 4 == 0:
            reference = torch.cat((images[original].float(), render_field(target[len(original):], *ISO, side=SIDE)))
            pixels = reference.mul(255).round().clamp(0, 255).byte()
            background = reference.new_tensor(BACKGROUND)
            matte = background.mul(255).round().byte()
            source = torch.where((pixels == matte).all(-1, keepdim=True), background, pixels.float()/255)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            code = encode(target)
            if reference is not None:
                with torch.no_grad():
                    image_code = model.image_code(source)
                code = code.lerp(image_code.to(code.dtype), image_code_mix)
            decoded = model.decode(code)
        alpha = target[..., 3]
        predicted = decoded[..., 3]
        color = ((decoded[..., :3] - target[..., :3]).abs().mean(-1) * alpha).sum() / alpha.sum()
        opacity = F.binary_cross_entropy(predicted, alpha, weight=1 + 3 * alpha)
        dice = 1 - 2 * (predicted * alpha).sum() / (predicted + alpha).sum()
        loss = color + opacity + .2 * dice
        detail = extra_loss(decoded, target) if extra_loss else None
        if detail is not None:
            loss = loss + detail
        if step % 4 == 0:
            if reference is None:
                reference = torch.cat((images[original].float(), render_field(target[len(original):], *ISO, side=SIDE)))
            loss = loss + 2 * F.l1_loss(render_field(decoded, *ISO, side=SIDE), reference)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 500 == 0 or step == steps:
            row = dict(step=step, loss=loss.item(), opacity_bce=opacity.item(), dice_error=dice.item())
            if detail is not None:
                row['color_detail_loss'] = detail.item()
            history.append(row)
            print(row, flush=True)
    torch.cuda.synchronize()
    return history, perf_counter() - started


@torch.inference_mode()
def evaluate(model, baseline, corpus, *, number=NUMBER, baseline_number=BASELINE,
             output_dir=OUT, additional_scenes=None):
    voxel_iou = import_module('000118').iou
    results = {'Singles': {}, 'Pairs': {}}
    held = [(name, obj) for group, name, obj in cohorts(data.ROOT, corpus.base) if group == 'unseen']
    fields = [surface_field(obj, SIDE, samples=640000, seed=731565).cuda() for _, obj in held]
    output = []

    def compare(group, name, target, reference_alpha):
        occupied = target[None, ..., 3] >= THRESHOLD
        scores = {}
        reconstructed = []
        for experiment_number, autoencoder in ((baseline_number, baseline), (number, model)):
            decoded = autoencoder.decode(autoencoder.encode(target[None]))
            voxel = float(voxel_iou(decoded[..., 3] >= THRESHOLD, occupied)[0])
            silhouettes = []
            for camera, alpha in zip(NOVEL, reference_alpha, strict=True):
                _, prediction = render_field(decoded, *camera, side=SIDE, return_alpha=True)
                silhouettes.append(float(voxel_iou(prediction >= THRESHOLD, alpha >= THRESHOLD)[0]))
            scores[str(experiment_number)] = dict(voxel_iou=voxel, silhouette_iou=mean(silhouettes))
            reconstructed.append(decoded)
        results[group][name] = scores
        index = len(output)
        for angle, camera in enumerate((ISO, NOVEL[0])):
            for label, field in zip(('target', str(baseline_number), str(number)), (target[None], *reconstructed), strict=True):
                path = f'{index}-{angle}-{label}.png'
                rgb = render_field(field, *camera, side=128)[0]
                pixels = rgb.flip(0).clamp(0, 1).mul(255).round().byte().cpu().numpy()
                Image.fromarray(pixels).save(output_dir / path)
        output.append((group, name, index))

    for (name, obj), field in zip(held, fields, strict=True):
        _, alpha = target_images(obj, SIDE, NOVEL)
        compare('Singles', name, field, alpha.cuda())
    for index, ((name, _), field) in enumerate(zip(held, fields, strict=True)):
        partner = (index + 1) % len(held)
        target = compose(sparse(field), sparse(fields[partner]), index * 2.39996)
        alpha = [render_field(target[None], *camera, side=SIDE, return_alpha=True)[1][0] for camera in NOVEL]
        compare('Pairs', f'{name} + {held[partner][0]}', target, alpha)
    if additional_scenes is not None:
        for group, name, target in additional_scenes([name for name, _ in held], fields):
            results.setdefault(group, {})
            alpha = [render_field(target[None], *camera, side=SIDE, return_alpha=True)[1][0] for camera in NOVEL]
            compare(group, name, target, alpha)
    return results, output


def report(results, pictures, elapsed, *, number=NUMBER, baseline_number=BASELINE,
           output_dir=OUT, title='Voxel compositions', description=None, manifest_link=None):
    if description is None:
        description = f"""Trained a randomly initialized voxel autoencoder with 117's architecture and 1,024-value latent.
The dataset has 8,192 distinct meshes and 8,192 distinct overlapping pair scenes. Each mesh appears
twice in the pairs. Including 42 existing color variants, the training set has 16,426 entries.
Pairs are built by shrinking and translating the cached voxel fields and merging their opacities.
Training used three original fields and three compositions in each of {STEPS:,} steps and took {elapsed / 60:.1f} minutes after caching."""
    if manifest_link is None:
        manifest_link = '<a href="pairs.json">Training pairs</a>'

    rows = []
    for group, entries in results.items():
        metrics = [mean(item[str(n)][key] for item in entries.values())
                   for key in ('voxel_iou', 'silhouette_iou') for n in (baseline_number, number)]
        wins = sum(item[str(number)]['voxel_iou'] > item[str(baseline_number)]['voxel_iou'] for item in entries.values())
        values = ''.join(f'<td>{value:.1%}</td>' for value in metrics)
        rows.append(f'<tr><th scope="row">{group}</th>{values}<td>{wins}/{len(entries)}</td></tr>')
    renders = []
    for group in results:
        renders.append(f'<h2>{group}</h2><table class="views"><tr><th>Object and view</th>'
                       f'<th>Voxel target</th><th>{baseline_number} reconstruction</th><th>{number} reconstruction</th></tr>')
        for category, name, index in pictures:
            if category != group:
                continue
            for angle, label in enumerate(('Isometric', 'Novel')):
                renders.append(f'<tr><th scope="row">{escape(name)}<br>{label}</th>')
                renders.extend(f'<td><img src="{index}-{angle}-{n}.png" alt="{n} for {escape(name)}"></td>'
                               for n in ('target', str(baseline_number), str(number)))
                renders.append('</tr>')
        renders.append('</table>')
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{number} · {title}</title>
<style>body{{background:#f1f1f1}}main{{max-width:1024px;margin:auto}}
td,th{{text-align:left;padding:.35rem}}.views{{width:100%;table-layout:fixed}}img{{width:100%}}</style>
<main><h1>{number} · {title}</h1>
<p><a href="../../{number:06}.py">Training script</a> · <a href="../{baseline_number}/index.html">Experiment {baseline_number}</a> ·
<a href="voxel-scores.json">Per-object scores</a> · {manifest_link}</p>
<p>{description}</p>
<h2>Unseen voxel reconstruction</h2>
<p>Voxel IoU uses opacity ≥ {THRESHOLD} on the 64³ grid. Silhouette IoU averages three rendered views
against mesh silhouettes for singles and voxel-target silhouettes for compositions. Both models receive the full voxel field.</p>
<table><tr><th>Input</th><th>{baseline_number} voxel IoU ↑</th><th>{number} voxel IoU ↑</th>
<th>{baseline_number} silhouette IoU ↑</th><th>{number} silhouette IoU ↑</th><th>{number} voxel wins</th></tr>{''.join(rows)}</table>
{''.join(renders)}</main></html>'''
    pending = output_dir / 'index.pending'
    pending.write_text(page, encoding='utf-8')
    pending.replace(output_dir / 'index.html')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    corpus, _, dataset, _ = data.expanded_corpus()
    pair_specs = pairing(corpus.specs)
    write_json(OUT / 'pairs.json', [
        dict(first=corpus.specs[left]['name'], second=corpus.specs[right]['name'], azimuth=angle)
        for left, right, angle in pair_specs
    ])
    parent_dir = data.DATA / str(BASELINE)
    baseline_info = training.read(parent_dir / 'provenance.json')
    assert training.digest(dataset) == baseline_info['dataset_sha256']
    config = baseline_info['config']
    text_config = dict(training.read(training.PARENT / 'provenance.json')['config'], width=config['width'])
    torch.manual_seed(MODEL_SEED)
    torch.set_float32_matmul_precision('high')
    model = training.LatentFields(training.Config.from_dict(text_config), config['latent_widths'], config['rgba_width'])
    del model.stages, model.image_encoder
    model.cuda()
    rates = baseline_info['schedule']['learning_rates']
    if args.report_only:
        saved = torch.load(CHECKPOINT, weights_only=True, mmap=True, map_location='cpu')
        model.load_state_dict(saved['state'])
        elapsed = saved['training_seconds']
    else:
        history, elapsed = fit(model, corpus, pair_specs, rates)
        pending = CHECKPOINT.with_suffix('.pending')
        torch.save(dict(state=model.state_dict(), history=history, training_seconds=elapsed), pending)
        pending.replace(CHECKPOINT)
    print('Training checkpoint ready. Evaluating unseen objects and pairs.', flush=True)
    source = parent_dir / baseline_info['checkpoint']
    assert training.digest(source) == baseline_info['checkpoint_sha256']
    inherited = torch.load(source, weights_only=True, mmap=True, map_location='cpu')['state']
    baseline = deepcopy(model)
    baseline.load_state_dict({key: inherited[key] for key in model.state_dict()})
    results, pictures = evaluate(model.eval(), baseline.eval(), corpus)
    write_json(OUT / 'voxel-scores.json', results)
    write_json(OUT / 'provenance.json', dict(experiment=NUMBER, initialization='random', comparison=BASELINE,
               checkpoint=str(CHECKPOINT.relative_to(OUT)), checkpoint_sha256=training.digest(CHECKPOINT),
               dataset_sha256=baseline_info['dataset_sha256'], distinct_meshes=PAIR_COUNT,
               synthetic_scenes=len(pair_specs), single_entries=len(corpus), total_entries=len(corpus) + len(pair_specs),
               parameters=sum(p.numel() for p in model.parameters()), model_seed=MODEL_SEED, pair_seed=PAIR_SEED,
               field_steps=STEPS, learning_rate=rates['field'], minimum_learning_rate=rates['field_min'],
               pair_scale=PAIR_SCALE, fallback_scale=FALLBACK_SCALE, training_seconds=elapsed,
               viewer='experimental'))
    report(results, pictures, elapsed)
    print('Report written', OUT / 'index.html', flush=True)


if __name__ == '__main__':
    main()
