"""Browser export and classic physical-render comparisons for radiance latent experiments."""
from pathlib import Path
from html import escape
import hashlib
import json
import sys
from statistics import mean
from types import SimpleNamespace

from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / 'data'
sys.path.insert(0, str(ROOT / 'scripts'))
from run_streamed_radiance_growth import bounded_embeddings, score_and_gate
from radiance_cycle.core import ISO, render_field
from radiance_cycle.data import surface_field
from radiance_cycle.streamed_data import unique_objects
from radiance_cycle.pose_evaluation import (NOVEL, UNSEEN, cohorts, foreground_error, prompt_rgb,
                                            render_source, target_images)
from radiance_cycle.reporting import write_json


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def export(model, corpus, parent, path, number):
    config = {**parent['config'], 'width': model.stages['text_to_image'].width,
              'rgba_width': model.rgba[0].out_features, 'image_field': 'latent101', 'decoder_attention_width': 0,
              'latent_dim': 1024, 'latent_widths': [model.field_encoder[0].out_features,
                  model.planes[0].out_features, model.image_encoder[1].out_features]}
    prompts = [dict(name=s['name'], description=s['description']) for s in corpus.specs]
    return export_state(model.state_dict(), config, path, number, prompts=prompts)


def export_state(state, config, path, number, **metadata):
    folder = HERE / 'model-viewer/published'
    folder.mkdir(exist_ok=True)
    key = digest(path)
    manifest = dict(experiment=number, checkpoint_sha256=key, tensors={}, config=config, **metadata)
    tmp = folder / f'latent-{number}.pending'
    with tmp.open('wb') as out:
        for name, tensor in state.items():
            half = tensor.numel() > 100000
            manifest['tensors'][name] = dict(offset=out.tell(), shape=list(tensor.shape),
                                             dtype='float16' if half else 'float32')
            out.write(tensor.cpu().numpy().astype('<f2' if half else '<f4').tobytes())
        manifest['weight_bytes'] = out.tell()
    tmp.replace(folder / (key + '.bin'))
    write_json(tmp, manifest)
    tmp.replace(folder / f'latent-{number}.json')
    print('Viewer ready', key, manifest['weight_bytes'])
    return manifest


class NovelViews:
    """Read each held-out target once for the four classic prompt groups."""

    def __init__(self, corpus):
        self.specs = corpus.specs
        self.views = torch.empty(len(corpus), 3, 64, 64, 3, device='cuda')
        for i in range(0, len(corpus), 16):
            ids = range(i, min(i + 16, len(corpus)))
            self.views[i:i+16].copy_(corpus.batch(ids, ('heldout',))['heldout'])

    def __len__(self):
        return len(self.specs)

    def batch(self, indices, keys):
        assert keys == ('heldout',)
        return {'heldout': self.views[indices.start:indices.stop]}


class TextPipeline(torch.nn.Module):
    field_key = 'image_to_field'
    config = SimpleNamespace(image_side=64)

    def __init__(self, model):
        super().__init__()
        self.model = model

    def run(self, text, *, end):
        assert end == self.field_key
        image = self.model.stages['text_to_image'](text)
        return self.model.decode(self.model.image_code(image))


def pictures(model, corpus, number, out_dir, baseline):
    compare = baseline >= 101
    blocks, metrics, examples = [], {}, []
    subjects = {s.get('source_object', s['name']).lower().replace(' ', '-') for s in corpus.specs}
    hashes = {s.get('source_sha256') for s in corpus.specs}
    folder = ROOT / 'pages/3d_games_and_rendering_research/neural-lod/jobines'
    if subjects.intersection(UNSEEN) or any(digest(folder / (n + '.glb')) in hashes for n in UNSEEN):
        raise ValueError('Held-out subject or mesh included in training')
    for index, (group, name, obj) in enumerate(cohorts(ROOT, corpus.base)):
        source = render_source(obj, 64, (0, 0, 0))
        image = prompt_rgb(source[None], source.new_tensor([17, 19, 26]) / 255).cuda()
        target = surface_field(obj, 64, samples=640000, seed=731565)[None].cuda()
        auto = model.decode(model.encode(target))
        inferred = model.decode(model.image_code(image))
        reference, alpha = target_images(obj, 64, NOVEL)
        results = {}
        for method, field in [('Image', inferred), ('Field', auto)]:
            losses, overlaps = [], []
            for i, camera in enumerate(NOVEL):
                rgb, opacity = render_field(field, *camera, side=64, return_alpha=True)
                losses.append(foreground_error(rgb.cpu(), reference[i:i+1], alpha[i:i+1]).item())
                inside, expected = opacity.cpu()[0] >= .5, alpha[i] >= .5
                overlaps.append(((inside & expected).sum() / (inside | expected).sum().clamp_min(1)).item())
            results[method] = dict(novel_rgb_rmse=mean(losses), novel_silhouette_iou=mean(overlaps))
        metrics.setdefault(group, {})[name] = results
        examples.append(dict(group=group, name=name, file=f'example-{index}-0-0.png'))
        columns = (['Mesh', f'{baseline} field', f'{number} field', f'{baseline} image', f'{number} image'] if compare else
                   ['Mesh', 'Field input', 'Decoded field code', 'Decoded image code'])
        parts = [f'<h3>{escape(name)} · <a href="../../model-viewer/index.html?example={index}">Try image in viewer</a></h3><table class="views"><tr><th>Angle</th>'
                 + ''.join(f'<th>{title}</th>' for title in columns) + '</tr>']
        for j, (label, camera) in enumerate([('Input', ISO), ('Novel', NOVEL[0])]):
            parts.append(f'<tr><th scope="row">{label}</th>')
            images = [image[0] if not j else reference[0]]
            images.extend(render_field(field, *camera, side=128)[0] for field in (target, auto, inferred))
            for col, rgb in enumerate(images):
                filename = f'example-{index}-{j}-{col}.png'
                pixels = rgb.flip(0).mul(255).round().clamp(0,255).byte().cpu().numpy()
                Image.fromarray(pixels).save(out_dir / filename)
                if compare and col == 1:
                    continue
                if compare and col >= 2:
                    parts.append(f'<td><img alt="{escape(name)} {label} {baseline}" src="../{baseline}/{filename}"></td>')
                parts.append(f'<td><img alt="{escape(name)} {label}" src="{filename}"></td>')
            parts.append('</tr>')
        blocks.append((group, ''.join(parts) + '</table>'))
    if compare:
        assert examples == read(DATA / str(baseline) / 'examples.json')
    write_json(out_dir / 'examples.json', examples)
    return blocks, metrics


def unseen_comparison(number):
    """Show paired measurements so large changes on one object are visible."""
    if number in (110, 111):
        labels = {n: f"{read(DATA / str(n) / 'provenance.json')['parameters']/1e6:.2f}M" for n in range(109, number + 1)}
        title = 'Model size and unseen objects'
        note = 'Every run uses the same 8,192 training subjects, step counts, learning rates and 1,024-value code.'
    elif number == 109:
        labels = {104: '4,096 objects', 106: '8,192 objects', 109: '8,192 objects · 50% more steps'}
        title = 'Training duration and unseen objects'
        note = 'Compare 106 and 109 to isolate training duration. Experiment 104 uses fewer objects and lower rates.'
    else:
        labels = {n: f'{1.1 ** (n-105):.4g}×' for n in range(105, number + 1)}
        title = 'Learning rates and unseen objects'
        note = 'Each run uses the same 8,192 training objects and seed. Multipliers are relative to 105.'
    runs = list(labels)
    scores = [read(DATA / str(n) / 'image-scores.json')['unseen'] for n in runs]
    names = scores[0].keys()
    assert all(items.keys() == names for items in scores)
    headings = ''.join(f'<th><a href="../{n}/index.html">{n}</a> · {labels[n]}</th>'
                       for n in runs)
    parts = [f'<h2>{title}</h2>',
             f'<p>{note} '
             'Each score averages three novel views predicted from a single image. '
             'Bold marks the best score per row.</p>']
    for key, label, best in [('novel_rgb_rmse', 'RGB error · lower is better', min),
                             ('novel_silhouette_iou', 'Silhouette IoU · higher is better', max)]:
        parts.append(f'<h3>{label}</h3><table><tr><th>Subject</th>{headings}</tr>')
        rows = {name: [items[name]['Image'][key] for items in scores] for name in names}
        rows['Mean'] = [mean(column) for column in zip(*rows.values())]
        for name, values in rows.items():
            parts.append(f'<tr><th scope="row">{escape(name)}</th>')
            for value in values:
                score = f'{value:.4f}'
                if value == best(values):
                    score = f'<strong>{score}</strong>'
                parts.append(f'<td>{score}</td>')
            parts.append('</tr>')
        parts.append('</table>')
    return ''.join(parts)


@torch.inference_mode()
def finish(model, corpus, text, parent, path, dataset_file, number, prompt_set):
    out_dir = DATA / str(number)
    sweep_trial = 112 <= number <= 117
    baseline = 111 if sweep_trial else {101: 99, 109: 106}.get(number, number - 1)
    prior = DATA / str(baseline)
    checkpoint = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
    schedule = {k: checkpoint[k] for k in ('steps', 'image_steps', 'text_steps', 'seed')}
    schedule['passes'] = schedule['steps'] * 6 / len(corpus)
    rates = checkpoint.get('learning_rates', dict(text=.0003, field=.001, field_min=.0001,
                                                  image=.0007, image_min=.00005))
    schedule['learning_rates'] = rates
    elapsed = checkpoint.get('training_seconds')
    manifest = export(model, corpus, parent, path, number)
    object_count = len(unique_objects(corpus.specs))
    blocks, metrics = pictures(model, corpus, number, out_dir, baseline)
    write_json(out_dir / 'image-scores.json', metrics)
    if baseline >= 101:
        prior_record = read(prior / 'provenance.json')
        if checkpoint['dataset'] == prior_record['dataset_experiment']:
            assert prior_record['dataset_sha256'] == digest(dataset_file)
        else:
            retained = read(DATA / prior_record['prompt_set'])['objects']
            assert retained == [s['name'] for s in corpus.specs[:len(retained)]]
        original = read(prior / 'image-scores.json')
    else:
        summary = read(prior / 'varied-angles-image-to-3d-scores.json')['summary']
    table = []
    for group in ('seen', 'unseen'):
        rows = []
        for method in ('Image', 'Field'):
            if baseline == 99 and method == 'Image':
                rows.append(('99 · Image', summary[group]['99']['canonical']))
            runs = [(number, metrics)]
            if baseline >= 101:
                assert original[group].keys() == metrics[group].keys()
                runs.insert(0, (baseline, original))
            for run, scores in runs:
                current = {k: mean(item[method][k] for item in scores[group].values())
                           for k in ('novel_rgb_rmse', 'novel_silhouette_iou')}
                print(run, group, method, current)
                rows.append((f'{run} · {method}', current))
        for label, row in rows:
            table.append(f'<tr><td>{group}</td><td>{label}</td><td>{row["novel_rgb_rmse"]:.4f}</td>'
                         f'<td>{row["novel_silhouette_iou"]:.4f}</td></tr>')
    prompts = read(DATA / prompt_set)
    assert prompts['objects'] == [s['name'] for s in corpus.specs]
    held = bounded_embeddings(prompts['held_out'], ROOT)
    groups = [('canonical', text)] + [(f'held_out_{i+1}', v) for i, v in enumerate(held)]
    print('Scoring four prompt groups on', len(corpus), 'entries')
    passed = score_and_gate(TextPipeline(model), NovelViews(corpus), groups, out_dir, baseline)
    gates = read(out_dir / 'quality-gate.json')['prompts']
    old = read(prior / 'quality-gate.json')['prompts']
    counts = {name: sum(p.numel() for p in module.parameters()) for name, module in model.named_children()}
    params = sum(counts.values())
    weight_bytes = manifest['weight_bytes']
    field, plane, image = manifest['config']['latent_widths']
    write_json(out_dir / 'provenance.json', dict(experiment=number, parent_experiment=100, dataset_experiment=checkpoint['dataset'],
        checkpoint=str(path.relative_to(out_dir)), checkpoint_sha256=digest(path), dataset_sha256=digest(dataset_file),
        prompt_set=prompt_set, object_count=object_count, training_entry_count=len(corpus),
        parameters=params, parameters_by_module=counts, weight_bytes=weight_bytes, config=manifest['config'],
        baseline=baseline, schedule=schedule, training_seconds=elapsed,
        quality_accepted=passed, quality_criterion='mean', viewer='experimental'))
    timing = f'Training took {elapsed:.1f} seconds excluding data loading and evaluation.' if elapsed else ''
    comparison = {
        101: 'The field autoencoder and image encoder share a decoder.',
        102: 'Field training drops from 12 passes in 101 to 9. The other stages keep their original schedules.',
        103: 'Compared with 102, the field encoder widens from 128 to 192 units, the plane decoder from 192 to 280 and the image encoder from 256 to 368. Training steps stay fixed.',
        105: 'The training set doubles from 4,096 to 8,192 objects. The model and step counts match 104. Each object receives about half as many passes. <a href="sources.jsonl">Added mesh credits and hashes</a> · <a href="../../prepare_105.py">Dataset preparation</a>',
        104: 'This run starts from the same initialization as 103 and increases all three step counts by 25%, rounded to whole batches.',
        110: 'First size increase. Each component targets 1.5× the parameters of 109.',
        111: 'Second size increase. Each component targets twice the parameters of 109.',
        109: 'Compared with 106, all three stages train for 50% more steps. The same seed, data and learning rates apply. The field and image encoders follow longer cosine schedules with the same minimum rates.',
        **{n: f'All three AdamW learning rates increase by 10% over {n-1}, including both cosine decay minimums. The data, seed, model and step counts stay fixed.'
           for n in (106, 107, 108)},
    }.get(number, 'Hyperparameter sweep at the 111 model size. <a href="../sweep-111/index.html">Sweep results</a>')
    if number in (110, 111):
        comparison += (' The wider <a href="../../widen_text.py">text network</a> starts with the same outputs '
                       'as the original pretrained network. All added channels train from the first stage.')
    sweep = unseen_comparison(number) if 107 <= number <= 111 else ''
    script = 'sweep_111.py' if sweep_trial else f'{number:06}.py'
    expanded = number == 105
    extra_column = '<th>105 · all entries</th>' if expanded else ''
    current_label = '105 · original entries' if expanded else str(number)
    html = [f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{number} · Radiance field latents</title><style>body{{background:#f1f1f1}}main{{max-width:1024px;margin:auto}}
    th,td{{text-align:left;padding:5px}}.views{{width:100%;table-layout:fixed}}.views th:first-child{{width:12%}}
    img{{width:100%}}th{{overflow-wrap:anywhere}}</style><main>
    <h1>{number} · Radiance field latents</h1><p><a href="../../model-viewer/index.html">Open recommended model</a>
    · <a href="../../{script}">Training script</a> · <a href="../../000101.py">Layers and training loop</a>
    · <a href="../{baseline}/index.html">Experiment {baseline}</a></p>
    <p>{comparison}</p>
    <p>{params:,} parameters · {weight_bytes / 1e6:.2f} MB of viewer weights · {timing}</p>
    <table><tr><th>Stage</th><th>Layers</th><th>Steps</th><th>Learning rate</th></tr>
    <tr><td>Text to RGB</td><td>384 → {manifest['config']['blocks']} attention blocks (width {manifest['config']['width']}, {manifest['config']['heads']} heads) → 64 × 64 × 3</td><td>{schedule['text_steps']:,}</td><td>{rates['text']:g} constant</td></tr>
    <tr><td>Field autoencoder</td><td>61,440 → {field} → 1,024 → {plane} → 98,304<br>Per voxel 8 → {manifest['config']['rgba_width']} → 4</td>
    <td>{schedule['steps']:,} (≈ {schedule['passes']:.2f} passes)</td><td>{rates['field']:g} → {rates['field_min']:.6f}</td></tr>
    <tr><td>Image to code</td><td>12,288 → {image} → 1,024</td><td>{schedule['image_steps']:,}</td><td>{rates['image']:g} → {rates['image_min']:.6f}</td></tr></table>
    <p>{object_count:,} objects across {len(corpus):,} entries including color variants.
    The field encoder measures color, opacity and depth along three axes of the 64³ grid and produces
    a 1,024-value code. The decoder generates three 64² feature planes. A shared dense network converts
    their summed features into RGBA at each voxel.</p><p>The image encoder learns frozen codes from
    mesh renders and generated images. Text uses the text-to-image weights from 100, further trained
    on the larger collection. The decoder receives only the code.</p>
    <h2>Novel views from one image or the full field</h2><p>Eight familiar and eight unseen subjects, three novel cameras each.
    Lower foreground RGB error and higher silhouette overlap are better. Image rows use
    only a single RGB view. Field rows use the full 3D target as input to the autoencoder.</p>
    <table><tr><th>Objects</th><th>Run</th><th>RGB RMSE</th><th>Silhouette IoU</th></tr>''', *table,
    f'''</table>{sweep}<h2>Text to 3D</h2><p>The older test varies wording for training subjects.
    Its threshold is 0.15937 mean RGB RMSE. The unseen images above test different objects.</p>
    <table><tr><th>Prompt group</th><th>{baseline}</th><th>{current_label}</th>{extra_column}</tr>''']
    for key, gate in gates.items():
        common = mean(gate['objects'][name]['rmse'] for name in old[key]['objects'])
        extra = f'<td>{gate["mean_rmse"]:.4f}</td>' if expanded else ''
        html.append(f'<tr><td>{key}</td><td>{old[key]["mean_rmse"]:.4f}</td><td>{common:.4f}</td>{extra}</tr>')
    html.append('</table><p>Each pair shows the input angle and one novel angle. The image encoder sees only the first mesh view. The other two novel angles also count toward the scores.</p>')
    for group in ('unseen', 'seen'):
        html.append(f'<h2>{group.title()} objects</h2>')
        html.extend(block for label, block in blocks if label == group)
    (out_dir / 'index.html').write_text('\n'.join(html) + '</main></html>')
    print('Report written', out_dir / 'index.html')
