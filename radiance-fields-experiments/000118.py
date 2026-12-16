"""Fine-tune image-to-voxel reconstruction from 117 using real mesh views."""
import argparse
from copy import deepcopy
from html import escape
from importlib import import_module
from statistics import mean
from time import perf_counter

from PIL import Image
import torch
from torch.nn import functional as F

data = import_module('000105')
training = data.training
from radiance_cycle.core import BACKGROUND, FACES, render_field
from radiance_cycle.data import surface_field
from radiance_cycle.framing import scale_source
from radiance_cycle.pose_evaluation import NOVEL, cohorts, render_source, target_images
from radiance_cycle.reporting import write_json

NUMBER = 118
PARENT = 117
OUT = data.DATA / str(NUMBER)
CHECKPOINT = OUT / 'runs/latent/training.pt'
SEED = 118
STEPS = 6000
LR = 0.00015
MIN_LR = 0.000055
SCALE = (0.8, 1.15)
CANONICAL_PROBABILITY = 0.25
THRESHOLD = 0.5


@torch.no_grad()
def cache_inputs(model, corpus, device):
    views = torch.empty((len(corpus), 1 + len(FACES), 64, 64, 3), dtype=torch.uint8, device=device)
    codes = torch.empty((len(corpus), 1024), device=device)
    for start in range(0, len(corpus), 16):
        stop = min(start + 16, len(corpus))
        batch = corpus.batch(range(start, stop), ('field', 'image', 'multiview'))
        codes[start:stop] = model.encode(batch['field'].to(device))
        faces = batch['multiview'].reshape(-1, 2, 64, 3, 64, 3)
        faces = faces.permute(0, 1, 3, 2, 4, 5).reshape(-1, 6, 64, 64, 3)
        images = torch.cat((batch['image'][:, None], faces), dim=1)
        views[start:stop] = images.mul(255).round().clamp(0, 255).byte()
        if start % 1024 == 0:
            print(f'Cached {stop:,}/{len(corpus):,} canonical codes and mesh views', flush=True)
    return views, codes


def fit(model, corpus, device):
    views, targets = cache_inputs(model, corpus, device)
    model.image_encoder.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.image_encoder.parameters(), lr=LR, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=MIN_LR)
    generator = torch.Generator(device=device).manual_seed(SEED)
    bg = torch.tensor(BACKGROUND, device=device)
    matte = (255 * bg).round().byte()
    history = []
    started = perf_counter()
    for step in range(1, STEPS + 1):
        ids = torch.randint(len(corpus), (32,), device=device, generator=generator)
        faces = torch.randint(1, 1 + len(FACES), (32,), device=device, generator=generator)
        canonical = torch.rand(32, device=device, generator=generator) < CANONICAL_PROBABILITY
        encoded = views[ids, torch.where(canonical, 0, faces)]
        images = torch.where((encoded == matte).all(-1, keepdim=True), bg, encoded.float() / 255)
        scales = torch.rand(32, device=device, generator=generator) * (SCALE[1] - SCALE[0]) + SCALE[0]
        # Centered zoom with background-colored padding. Canonical samples keep their framing.
        augmented = scale_source(images - bg, scales) + bg
        images = torch.where(canonical[:, None, None, None], images, augmented)
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model.image_code(images), targets[ids])
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 500 == 0 or step == STEPS:
            history.append(dict(step=step, loss=loss.item()))
            print(f'Image step {step}/{STEPS} · latent MSE {loss.item():.5f}', flush=True)
    torch.cuda.synchronize()
    return history, perf_counter() - started


def iou(prediction, reference):
    intersection = (prediction & reference).flatten(1).sum(1)
    union = (prediction | reference).flatten(1).sum(1)
    return intersection / union.clamp_min(1)


def save_image(image, filename):
    rgb = (image.flip(0).clamp(0, 1) * 255).round().byte().cpu().numpy()
    Image.fromarray(rgb).save(OUT / filename)


@torch.inference_mode()
def evaluate(model, parent_encoder, corpus):
    # These mesh camera offsets are distinct from the six training angles and the output cameras.
    angles = ((-38, 13, 0), (32, -19, 0), (71, 8, 0))
    scales = (.82, 1.08, 1.14)
    conditions = ('Canonical', 'Angle', 'Scale', 'Angle and scale')
    results = {}
    pictures = []
    bg = next(model.parameters()).new_tensor(BACKGROUND)
    for group, name, obj in cohorts(data.ROOT, corpus.base):
        canonical = render_source(obj, 64, (0, 0, 0))[None].cuda()
        posed = torch.stack([render_source(obj, 64, angle) for angle in angles]).cuda()
        new_scale = bg.new_tensor(scales)
        inputs = (canonical, posed, scale_source(canonical.expand(3, -1, -1, -1), new_scale),
                  scale_source(posed, new_scale))
        target = surface_field(obj, 64, samples=640000, seed=731565)[None].cuda()
        _, alpha = target_images(obj, 64, NOVEL)
        masks = (alpha >= THRESHOLD).cuda()
        occupied = target[..., 3] >= THRESHOLD
        reconstructed = model.decode(model.encode(target))
        reference = float(iou(reconstructed[..., 3] >= THRESHOLD, occupied)[0])
        row = dict(full_field_voxel_iou=reference, inputs={})
        for condition, rgba in zip(conditions, inputs, strict=True):
            images = rgba[..., :3] + (1 - rgba[..., 3:]) * bg
            images = (images.clamp(0, 1) * 255).round() / 255
            fields = (model.decode(parent_encoder(images - bg)),
                      model.decode(model.image_code(images)))
            scores = {}
            for number, field in zip((PARENT, NUMBER), fields, strict=True):
                overlap = iou(field[..., 3] >= THRESHOLD, occupied).mean()
                silhouettes = []
                for camera, mask in zip(NOVEL, masks, strict=True):
                    _, rendered = render_field(field, *camera, side=64, return_alpha=True)
                    silhouettes.append(iou(rendered >= THRESHOLD, mask))
                scores[str(number)] = dict(voxel_iou=float(overlap),
                                           silhouette_iou=float(torch.stack(silhouettes).mean()))
            row['inputs'][condition] = scores
            if group == 'unseen' and condition == 'Angle and scale':
                index = len(pictures)
                save_image(images[0], f'input-{index}.png')
                reference_rgb, _ = target_images(obj, 64, NOVEL[:1])
                save_image(reference_rgb[0], f'target-{index}.png')
                save_image(render_field(reconstructed, *NOVEL[0], side=128)[0], f'field-{index}.png')
                for number, field in zip((PARENT, NUMBER), fields, strict=True):
                    save_image(render_field(field[:1], *NOVEL[0], side=128)[0], f'{number}-{index}.png')
                pictures.append((name, index))
        results.setdefault(group, {})[name] = row
    return results, pictures


def report(results, pictures, elapsed):
    summary = []
    for condition in ('Canonical', 'Angle', 'Scale', 'Angle and scale'):
        rows = [item['inputs'][condition] for item in results['unseen'].values()]
        values = [mean(row[str(number)][metric] for row in rows)
                  for metric in ('voxel_iou', 'silhouette_iou') for number in (PARENT, NUMBER)]
        wins = sum(row[str(NUMBER)]['voxel_iou'] > row[str(PARENT)]['voxel_iou'] for row in rows)
        cells = ''.join(f'<td>{value:.1%}</td>' for value in values)
        summary.append(f'<tr><th scope="row">{condition}</th>{cells}<td>{wins}/{len(rows)}</td></tr>')
    cards = []
    for name, i in pictures:
        cells = ''.join(f'<td><img src="{filename}-{i}.png" alt="{label} for {escape(name)}"></td>'
                        for filename, label in [('input', 'Input'), ('target', 'Reference'),
                                                ('field', 'Full-field autoencoder'),
                                                ('117', '117'), ('118', '118')])
        cards.append(f'<tr><th scope="row">{escape(name)}</th>{cells}</tr>')
    full_field = mean(row['full_field_voxel_iou'] for row in results['unseen'].values())
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>118 · Camera and scale variation</title>
<style>body{{background:#f1f1f1}}main{{max-width:1024px;margin:auto}}
td,th{{text-align:left;padding:.35rem}}.views{{width:100%;table-layout:fixed}}img{{width:100%;image-rendering:auto}}</style>
<main><h1>118 · Camera and scale variation</h1>
<p><a href="../../000118.py">Training script</a> · <a href="../117/index.html">Experiment 117</a> ·
<a href="voxel-scores.json">Per-object scores</a></p>
<p>Fine-tuned 117's image encoder for {STEPS:,} steps on 8,192 objects. Training used the canonical
mesh render for 25% of samples and one of six mesh views with 0.80–1.15× apparent scale for the rest.
The learning rate decayed from {LR:g} to {MIN_LR:g}. Only the image encoder trained.
The checkpoint contains the image encoder and frozen field autoencoder. Training took {elapsed:.0f} seconds after caching.</p>
<h2>Unseen voxel reconstruction</h2>
<p>Voxel IoU measures overlap in the canonical 64³ grid at opacity ≥ {THRESHOLD}.
Silhouette IoU averages three output views. Each perturbed condition uses three inputs per object.
The frozen autoencoder reaches {full_field:.1%} voxel IoU when given the full field input.</p>
<table><tr><th>Input</th><th>117 voxel IoU</th><th>118 voxel IoU</th>
<th>117 silhouette IoU</th><th>118 silhouette IoU</th><th>118 voxel wins</th></tr>
{''.join(summary)}</table>
<h2>Unseen objects with camera and scale variation</h2>
<table class="views"><tr><th>Object</th><th>Input</th><th>Mesh at output angle</th>
<th>Full-field autoencoder</th><th>117 from image</th><th>118 from image</th></tr>{''.join(cards)}</table></main></html>'''
    pending = OUT / 'index.pending'
    pending.write_text(page, encoding='utf-8')
    pending.replace(OUT / 'index.html')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    corpus, _, dataset, _ = data.expanded_corpus()
    parent_dir = data.DATA / str(PARENT)
    parent = training.read(parent_dir / 'provenance.json')
    source = parent_dir / parent['checkpoint']
    assert training.digest(source) == parent['checkpoint_sha256']
    assert training.digest(dataset) == parent['dataset_sha256']
    config = dict(training.read(training.PARENT / 'provenance.json')['config'], width=parent['config']['width'])
    model = training.LatentFields(training.Config.from_dict(config), parent['config']['latent_widths'],
                                  parent['config']['rgba_width'])
    model.stages.clear()
    inherited = torch.load(source, mmap=True, weights_only=True, map_location='cpu')['state']
    inherited = {key: value for key, value in inherited.items() if not key.startswith('stages.')}
    model.load_state_dict(inherited)
    model.requires_grad_(False).eval().cuda()
    parent_encoder = deepcopy(model.image_encoder)
    if args.report_only:
        checkpoint = torch.load(CHECKPOINT, mmap=True, weights_only=True, map_location='cpu')
        model.load_state_dict(checkpoint['state'])
        elapsed = checkpoint['training_seconds']
    else:
        history, elapsed = fit(model, corpus, 'cuda')
        pending = CHECKPOINT.with_suffix('.pending')
        torch.save(dict(state=model.state_dict(), training_seconds=elapsed, history=history), pending)
        pending.replace(CHECKPOINT)
    for key, value in model.state_dict().items():
        if not key.startswith('image_encoder.'):
            assert torch.equal(value.cpu(), inherited[key]), key
    print('Verified frozen field weights. Evaluating matched held-out inputs.', flush=True)
    results, pictures = evaluate(model.eval(), parent_encoder, corpus)
    write_json(OUT / 'voxel-scores.json', results)
    write_json(OUT / 'provenance.json', dict(experiment=NUMBER, parent_experiment=PARENT,
               checkpoint=str(CHECKPOINT.relative_to(OUT)), checkpoint_sha256=training.digest(CHECKPOINT),
               source_checkpoint_sha256=parent['checkpoint_sha256'], dataset_sha256=parent['dataset_sha256'],
               image_steps=STEPS, learning_rate=LR, minimum_learning_rate=MIN_LR, seed=SEED,
               scale_range=SCALE, canonical_probability=CANONICAL_PROBABILITY,
               training_seconds=elapsed, viewer='experimental', voxel_threshold=THRESHOLD))
    report(results, pictures, elapsed)
    print('Report written', OUT / 'index.html', flush=True)


if __name__ == '__main__':
    main()
