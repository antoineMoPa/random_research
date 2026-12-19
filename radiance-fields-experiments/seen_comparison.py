"""Compare reconstructions of identical, deterministically sampled training entries."""
import argparse
from html import escape
from importlib import import_module
import json
from pathlib import Path
from statistics import mean
import time

from PIL import Image
import torch

pipeline = import_module('000122')
DATA = pipeline.training.DATA
OUT = DATA / 'seen-comparison'
NUMBERS = (128, 129, 130, 131)


def examples():
    corpus, _, _, _ = pipeline.scenes.data.expanded_corpus()
    pairs = pipeline.fields.pairing(corpus.specs)
    quads = pipeline.scenes.groups_of_four(pairs, round((len(corpus) + len(pairs)) / 3))
    rng = torch.Generator().manual_seed(20261218)

    def sample(count, size):
        return torch.randperm(count, generator=rng)[:size].tolist()

    def field(index):
        raw = corpus.target('field', index)
        return pipeline.fields.sparse(raw)

    def name(index):
        return corpus.specs[index]['name']

    def dense(sparse):
        ids, rgba = sparse
        result = torch.zeros(64**3, 4)
        result[ids.long()] = rgba.float()
        return result.reshape(64, 64, 64, 4)

    for index in sample(len(corpus), 16):
        yield 'Singles', name(index), dense(field(index)), corpus.target('image', index).half().float()
    for index in sample(len(pairs), 8):
        left, right, angle = pairs[index]
        target = dense(pipeline.fields.sparse(pipeline.fields.compose(field(left), field(right), angle)))
        yield 'Pairs', f'{name(left)} + {name(right)}', target, None
    for index in sample(len(quads), 8):
        members, angle = quads[index]
        target = dense(pipeline.fields.sparse(pipeline.scenes.four_object_scene(
            [field(member) for member in members], angle)))
        yield 'Four objects', ' + '.join(map(name, members)), target, None


@torch.inference_mode()
def evaluate(number, device):
    recipe = import_module(f'{number:06}')
    info = json.loads((DATA / str(number) / 'provenance.json').read_text())
    checkpoint = DATA / str(number) / info['checkpoint']
    factory = recipe.build_model if hasattr(recipe, 'build_model') else recipe.previous.build_model
    # Keep the large parameter matrices memory-mapped on CPU.
    model = factory(info['latent_dim'])
    state = torch.load(checkpoint, mmap=True, weights_only=True, map_location='cpu')['state']
    model.load_state_dict(state, assign=True)
    model.to(device).eval()
    folder = OUT / str(number)
    folder.mkdir(parents=True, exist_ok=True)
    iou = import_module('000118').iou
    results = []

    def save(rgb, path):
        Image.fromarray(pipeline.quantize(rgb).flip(0).cpu().numpy()).save(path, lossless=True, exact=True)

    for index, (group, name, field, rgb) in enumerate(examples()):
        target = field[None].to(device)
        if rgb is None:
            rgb = pipeline.render_field(target, *pipeline.ISO, side=64)[0]
        rgb = rgb[None].to(device)
        bg = rgb.new_tensor(pipeline.BACKGROUND)
        pixels = pipeline.quantize(rgb)
        source = torch.where((pixels == pipeline.quantize(bg)).all(-1, keepdim=True), bg, pixels.float()/255)
        outputs = {'Image': model.decode(model.image_code(source)), 'Field': model.decode(model.encode(target))}
        save(source[0], folder / f'input-{index}.webp')
        for route, value in {'Target': target, **outputs}.items():
            for view, camera in enumerate((pipeline.ISO, pipeline.NOVEL[0])):
                save(pipeline.render_field(value, *camera, side=128)[0], folder / f'{route}-{index}-{view}.webp')
        alpha = target[..., 3]
        entry = dict(group=group, name=name)
        for route, value in outputs.items():
            entry[route] = dict(voxel_iou=float(iou(value[..., 3] >= .5, alpha >= .5)[0]),
                                rgb_mae=float(((value[..., :3]-target[..., :3]).abs().mean(-1)*alpha).sum()/alpha.sum()))
        results.append(entry)
        print(number, index, group, name, flush=True)
    (folder / 'scores.json').write_text(json.dumps(results, indent=2))


def report():
    complete = {n: json.loads((OUT / str(n) / 'scores.json').read_text())
                for n in NUMBERS if (OUT / str(n) / 'scores.json').exists()}
    html = ['<!doctype html><meta charset="utf-8"><title>Seen training objects</title>',
            '<style>body{background:#f1f1f1}main{max-width:1024px;margin:auto}table{border-collapse:collapse;width:100%}td,th{padding:5px;text-align:left}img{width:100%;display:block} .scroll{overflow:auto} .views{table-layout:fixed;min-width:800px}tr{border-bottom:1px solid #ccc}</style><main>',
            '<h1>Seen training objects</h1><p><a href="../index.html">Experiments</a> · <a href="../../seen_comparison.py">Evaluation script</a></p>',
            '<p>Same 16 single training entries, 8 two-object compositions and 8 four-object compositions for every model. Inputs and target voxel fields reproduce the training cache. Seen scores are from these entries. Unseen scores use the existing 24 held-out scenes. RGB error measures target-opacity-weighted voxel color error.</p>',
            '<table><tr><th>Experiment</th><th>Group</th><th>Seen voxel IoU</th><th>Unseen voxel IoU</th><th>Seen image IoU</th><th>Unseen image IoU</th><th>Voxel RGB error ↓</th><th>Image RGB error ↓</th></tr>']
    for n, entries in complete.items():
        unseen = json.loads((DATA / str(n) / 'voxel-scores.json').read_text())
        for group in ('Singles','Pairs','Four objects'):
            seen = [e for e in entries if e['group']==group]
            held = list(unseen[group].values())
            vals = [mean(e[r]['voxel_iou'] for e in subset) for r in ('Field','Image') for subset in (seen,held)]
            vals += [mean(e[r]['rgb_mae'] for e in seen) for r in ('Field','Image')]
            html.append(f'<tr><th>{n}</th><td>{group}</td>'+''.join(f'<td>{v:.1%}</td>' for v in vals)+'</tr>')
    html.append('</table>')
    pending = [str(n) for n in NUMBERS if n not in complete]
    if pending:
        html.append('<p>Pending evaluation: '+', '.join(pending)+'</p>')
    if complete:
        first = next(iter(complete))
        for i, entry in enumerate(complete[first]):
            html.append(f'<h2>{escape(entry["group"])} · {escape(entry["name"])}</h2><div class="scroll"><table class="views"><tr><th>Input</th><th>Target ISO</th><th>Target novel view</th></tr><tr>')
            html.extend(f'<td><img src="{first}/{filename}.webp"></td>' for filename in (f'input-{i}',f'Target-{i}-0',f'Target-{i}-1'))
            html.append('</tr></table><table class="views"><tr><th>Model</th><th>Image → voxel ISO</th><th>Image → voxel novel</th><th>Voxel → voxel ISO</th><th>Voxel → voxel novel</th></tr>')
            for n in complete:
                html.append(f'<tr><th>{n}</th>'+''.join(f'<td><img src="{n}/{route}-{i}-{view}.webp"></td>' for route in ('Image','Field') for view in (0,1))+'</tr>')
            html.append('</table></div>')
    html.append('</main>')
    pending_path = OUT / 'index.pending'
    pending_path.write_text('\n'.join(html))
    pending_path.replace(OUT / 'index.html')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('numbers', nargs='*', type=int, default=list(NUMBERS))
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    report()
    for number in args.numbers:
        while not (DATA / str(number) / 'provenance.json').exists():
            if not args.wait:
                break
            time.sleep(30)
        else:
            evaluate(number, args.device)
            report()
