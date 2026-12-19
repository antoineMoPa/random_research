"""Screen 14 logarithmic learning rates on a one-eighth-size experiment 131."""
import argparse
import fcntl
from html import escape
from importlib import import_module
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

import torch
from torch import nn

combined = import_module('000131')
pipeline = combined.grid.pipeline
DATA = pipeline.training.DATA
OUT = DATA / 'sweep-132'
LATENT = 2048
FIELD_STEPS = 6000
IMAGE_STEPS = 4000
RATES = [10 ** (-5 + i * (torch.log10(torch.tensor(.03)).item() + 5) / 13) for i in range(14)]
RATES[-1] = .03


class PlaneLayout(nn.Module):
    def forward(self, value):
        return value.reshape(-1, 3, 4, 64, 64).permute(0, 1, 3, 4, 2)


class SmallModel(nn.Module):
    def __init__(self):
        super().__init__()
        coordinates = combined.grid.funnel.previous.AddCoordinates
        self.field_stem = nn.Sequential(
            coordinates(3),
            nn.Conv3d(7, 4, 3, padding=1), nn.ReLU(),
            nn.Conv3d(4, 4, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv3d(4, 8, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        self.field_encoder = nn.Sequential(
            combined.grid.ChannelGroups(2 * 16**3, LATENT), nn.LayerNorm(LATENT),
        )
        self.image_encoder = nn.Sequential(
            nn.Sequential(
                coordinates(2),
                nn.Conv2d(5, 8, 3, padding=1), nn.ReLU(),
                nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                nn.Flatten(),
            ),
            nn.Linear(32 * 16**2, LATENT), nn.LayerNorm(LATENT),
        )
        self.planes = nn.Sequential(
            nn.Linear(LATENT, 32 * 16**2), nn.ReLU(), nn.Unflatten(1, (32, 16, 16)),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(16, 12, 3, padding=1), PlaneLayout(),
        )
        self.color_planes = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 12, 4, stride=2, padding=1), PlaneLayout(),
        )
        self.rgba = nn.Sequential(nn.Linear(4, 24), nn.ReLU(), nn.Linear(24, 1))
        self.rgb = nn.Sequential(nn.Linear(4, 24), nn.ReLU(), nn.Linear(24, 3))
        with torch.no_grad():
            self.rgba[-1].bias.fill_(-4)

    def encode(self, field):
        return self.field_encoder(self.field_stem(field))

    def image_code(self, image):
        return self.image_encoder(image - image.new_tensor(pipeline.BACKGROUND))

    @staticmethod
    def features(planes):
        xy, xz, yz = planes.unbind(1)
        return xy[:, :, :, None] + xz[:, :, None, :] + yz[:, None, :, :]

    def decode(self, code):
        shared = self.planes[:3](code)
        alpha = self.rgba(self.features(self.planes[3:](shared)))
        rgb = self.rgb(self.features(self.color_planes(shared)))
        return torch.cat((rgb, alpha), dim=-1).float().sigmoid()


def folder(index):
    return OUT / f'{index + 1:02}'


def save_json(path, value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, indent=2))
    pending.replace(path)


def trial(index):
    out = folder(index)
    out.mkdir(parents=True, exist_ok=True)
    rate = RATES[index]
    torch.manual_seed(pipeline.SEED)
    torch.set_float32_matmul_precision('high')
    corpus, _, dataset, _ = pipeline.scenes.data.expanded_corpus()
    reference = pipeline.training.read(DATA / '121/provenance.json')
    assert pipeline.training.digest(dataset) == reference['dataset_sha256']
    pairs = pipeline.fields.pairing(corpus.specs)
    quads = pipeline.scenes.groups_of_four(pairs, round((len(corpus) + len(pairs)) / 3))
    model = SmallModel().cuda()
    model.image_encoder.requires_grad_(False).cpu()
    rates = dict(field=rate, field_min=rate * .1)
    print(f'Rate {rate:.8g}, {sum(p.numel() for p in model.parameters()):,} parameters', flush=True)
    history, seconds = pipeline.scenes.fit(
        model, corpus, pairs, quads, FIELD_STEPS, rates,
        encode=model.encode, host_cache=True, extra_loss=combined.voxel_loss)
    model.image_encoder.cuda()
    pipeline.IMAGE_STEPS = IMAGE_STEPS
    pipeline.IMAGE_LR = rate * .7
    pipeline.IMAGE_MIN_LR = pipeline.IMAGE_LR * (.000055 / .00077)
    image_history, image_seconds = pipeline.train_images(
        model, corpus, pairs, quads, extra_loss=combined.image_loss)
    scores, samples = pipeline.evaluate(model.eval(), corpus, out)
    # Save only a candidate that can improve the current best field IoU.
    value = mean(entry['Field']['voxel_iou'] for group in scores.values() for entry in group.values())
    prior = [json.loads(p.read_text())['field_iou'] for p in OUT.glob('*/result.json')]
    if not prior or value > max(prior):
        pipeline.save_checkpoint(OUT / 'runs' / f'candidate-{index+1:02}.pt', state=model.state_dict(),
                                 rate=rate, latent_dim=LATENT)
    result = dict(rate=rate, image_lr=pipeline.IMAGE_LR, field_iou=value,
                  image_iou=mean(entry['Image']['voxel_iou'] for group in scores.values() for entry in group.values()),
                  color={route: pipeline.rendered_color_scores(out, samples, route) for route in ('Field', 'Image')},
                  parameters=sum(p.numel() for p in model.parameters()),
                  field_seconds=seconds, image_seconds=image_seconds,
                  field_history=history, image_history=image_history, scores=scores, samples=samples)
    views(out, index, result)
    save_json(out / 'result.json', result)


def views(out, index, result):
    html = ['<!doctype html><meta charset="utf-8"><title>LR sweep trial</title>',
            '<style>body{background:#f1f1f1}main{max-width:1024px;margin:auto}table{width:100%;table-layout:fixed}img{width:100%}td,th{text-align:left}</style><main>',
            f'<h1>Trial {index + 1} · LR {result["rate"]:.5g}</h1><p><a href="../index.html">Sweep results</a></p>']
    for i, row in enumerate(result['samples']):
        html.append(f'<h2>{escape(row["group"])} · {escape(row["name"])}</h2><table><tr><th>View</th><th>Input</th><th>Target</th><th>Image → voxel</th><th>Voxel → voxel</th></tr>')
        for angle, label in ((0, 'Isometric'), (1, 'Novel')):
            html.append(f'<tr><th>{label}</th><td><img src="input-{i}.webp"></td>'+''.join(
                f'<td><img src="{route}-{i}-{angle}.webp"></td>' for route in ('Target','Image','Field'))+'</tr>')
        html.append('</table>')
    (out / 'index.html').write_text('\n'.join(html)+'</main>')


def report(active=None):
    rows = []
    results = {}
    for i, rate in enumerate(RATES):
        path = folder(i) / 'result.json'
        if path.exists():
            results[i] = json.loads(path.read_text())
            r = results[i]
            metrics = [r['field_iou'], r['image_iou'],
                       *(r['color']['Field'] or [None, None]),
                       *(r['color']['Image'] or [None, None])]
            status = ''.join(f'<td>{v:.2%}</td>' if v is not None else '<td>—</td>' for v in metrics)
            title = f'<a href="{i+1:02}/index.html">{i+1}</a>'
        else:
            title = str(i+1)
            state = 'Running' if active == i else 'Failed' if (OUT / 'runs' / f'trial-{i+1:02}.failed').exists() else 'Queued'
            status = f'<td colspan="6">{state}</td>'
        rows.append(f'<tr><th>{title}</th><td>{rate:.5g}</td><td>{rate*.7:.5g}</td>{status}</tr>')
    best = max(results, key=lambda i: results[i]['field_iou']) if results else None
    summary = f'<p>Best field IoU so far: trial {best+1}, LR {RATES[best]:.5g}.</p>' if best is not None else ''
    html = f'''<!doctype html><meta charset="utf-8"><title>132 · Learning rate sweep</title>
<style>body{{background:#f1f1f1}}main{{max-width:1024px;margin:auto}}td,th{{padding:.4rem;text-align:left}}table{{border-collapse:collapse}}tr{{border-bottom:1px solid #ccc}}</style>
<main><h1>132 · Learning rate sweep</h1><p><a href="../index.html">Experiments</a> · <a href="../../sweep_132.py">Python script</a></p>
<p>14 logarithmically spaced rates, 0.00001 to 0.03. 131 architecture at approximately one eighth of the parameters, 2,048 latent values and the same 64³ voxel resolution. Each trial starts from the same random initialization and uses the same 21,901 training entries, {FIELD_STEPS:,} voxel steps and {IMAGE_STEPS:,} image steps. Cosine decay uses the original minimum-to-start ratios. The image rate is 70% of the voxel rate. These shortened runs screen learning rates using the same 24 held-out scenes.</p>
<p>{len(results)} of 14 completed.</p>{summary}
<table><tr><th>Trial</th><th>Voxel LR</th><th>Image LR</th><th>Voxel IoU ↑</th><th>Image IoU ↑</th><th>Voxel chroma</th><th>Voxel RGB error ↓</th><th>Image chroma</th><th>Image RGB error ↓</th></tr>{''.join(rows)}</table></main>'''
    pending = OUT / 'index.pending'
    pending.write_text(html)
    pending.replace(OUT / 'index.html')
    # Keep the best field checkpoint; all scores and renderings survive.
    if best is not None and (OUT / 'runs' / f'candidate-{best+1:02}.pt').exists():
        for p in (OUT / 'runs').glob('candidate-*.pt'):
            if p.name != f'candidate-{best+1:02}.pt':
                p.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial', type=int, choices=range(14))
    parser.add_argument('--initialize', action='store_true')
    args = parser.parse_args()
    if args.trial is not None:
        trial(args.trial)
        return
    OUT.mkdir(exist_ok=True)
    if args.initialize:
        report()
        return
    local = OUT / 'runs'
    local.mkdir(exist_ok=True)
    with (local / 'sweep.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Wait for the complete 129–131 GPU queue, including its diagnostics.
        with (DATA / '131/runs/latent/queue.lock').open('a') as previous:
            print('Waiting for experiment 131 and its diagnostic reports', flush=True)
            fcntl.flock(previous, fcntl.LOCK_EX)
            for i in range(14):
                out = folder(i)
                if (out / 'result.json').exists():
                    continue
                out.mkdir(exist_ok=True)
                (local / f'trial-{i+1:02}.failed').unlink(missing_ok=True)
                report(active=i)
                print(f'Trial {i+1}/14 with LR {RATES[i]:.6g}', flush=True)
                with (local / f'trial-{i+1:02}.log').open('a') as log:
                    proc = subprocess.run([sys.executable, '-u', __file__, '--trial', str(i)],
                                          stdout=log, stderr=subprocess.STDOUT)
                if proc.returncode or not (out / 'result.json').exists():
                    (local / f'trial-{i+1:02}.failed').touch()
                report()


if __name__ == '__main__':
    main()
