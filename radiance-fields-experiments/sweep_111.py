"""Run the six 90.9M-parameter trials. Rerun this script to resume."""
import argparse
import fcntl
from html import escape
from importlib import import_module
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
OUT = DATA / 'sweep-111'
BASE = 111
# One change per trial except 117, which extends both 3D stages.
TRIALS = {
    112: ('Field LR −25%', dict(field_lr_scale=.75)),
    113: ('Field LR +25%', dict(field_lr_scale=1.25)),
    114: ('Image LR −25%', dict(image_lr_scale=.75)),
    115: ('Image LR +25%', dict(image_lr_scale=1.25)),
    116: ('Image steps +50%', dict(image_steps=17438)),
    117: ('Field and image steps +50%', dict(steps=17459, image_steps=17438)),
}


def read(path):
    return json.loads(path.read_text())


def completed(number):
    return (DATA / str(number) / 'index.html').is_file()


def run_trial(number, report_only):
    data = import_module('000105')
    kwargs = dict(steps=11639, text_steps=11625, image_steps=11625)
    kwargs.update(TRIALS[number][1])
    sys.argv[1:] = ['--report-only'] if report_only else []
    data.training.main(number=number, widths=(384, 560, 736), text_width=248,
                       rgba_width=48, dataset=data.expanded_corpus, lr_scale=1.10,
                       save_intermediate=False, **kwargs)


def report(failures=(), active=None):
    reference = read(DATA / str(BASE) / 'image-scores.json')['unseen']
    scores = []
    status = []
    for number, (label, _) in {BASE: ('Existing baseline', {}), **TRIALS}.items():
        folder = DATA / str(number)
        if not completed(number):
            state = 'Failed' if number in failures else 'Running' if number == active else 'Pending'
            log = f' · <a href="../{number}/run.log">Log</a>' if (folder / 'run.log').is_file() else ''
            status.append(f'<li>{number} · {escape(label)} · {state}{log}</li>')
            continue
        unseen = read(folder / 'image-scores.json')['unseen']
        assert unseen.keys() == reference.keys()
        field_iou = mean(row['Field']['novel_silhouette_iou'] for row in unseen.values())
        image_iou = mean(row['Image']['novel_silhouette_iou'] for row in unseen.values())
        image_rgb = mean(row['Image']['novel_rgb_rmse'] for row in unseen.values())
        wins = sum(row['Field']['novel_silhouette_iou'] > reference[name]['Field']['novel_silhouette_iou']
                   for name, row in unseen.items())
        scores.append(dict(number=number, label=label, field_iou=field_iou, image_iou=image_iou,
                           image_rgb=image_rgb, wins=wins, unseen=unseen))
    ranked = []
    for row in sorted(scores, key=lambda row: (-row['field_iou'], row['number'])):
        number = row['number']
        ranked.append(f'<tr><td><a href="../{number}/index.html">{number}</a></td><td>{escape(row["label"])}</td>'
                      f'<td>{row["field_iou"]:.1%}</td><td>{row["wins"]}/{len(reference)}</td>'
                      f'<td>{row["image_iou"]:.1%}</td><td>{row["image_rgb"]:.4f}</td></tr>')
    details = []
    for mode, metric, label in [
        ('Field', 'novel_silhouette_iou', 'Full-field silhouette IoU'),
        ('Image', 'novel_silhouette_iou', 'Single-image silhouette IoU'),
        ('Image', 'novel_rgb_rmse', 'Single-image RGB error'),
    ]:
        ordered = sorted(scores, key=lambda row: row['number'])
        details.append(f'<h2>{label} by object</h2><table><tr><th>Object</th>')
        details.extend(f'<th>{row["number"]}</th>' for row in ordered)
        details.append('</tr>')
        for name in reference:
            details.append(f'<tr><th scope="row">{escape(name)}</th>')
            details.extend(f'<td>{row["unseen"][name][mode][metric]:.4f}</td>' for row in ordered)
            details.append('</tr>')
        details.append('</table>')
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>90.9M radiance model sweep</title>
<style>body{{background:#f1f1f1}}main{{max-width:1024px;margin:auto;padding:0 1rem}}
th,td{{text-align:left;padding:.3rem .5rem}}table{{border-collapse:collapse}}</style>
<main><p><a href="../index.html">Radiance experiments</a> ·
<a href="../../sweep_111.py">Sweep script</a></p>
<h1>90.9M radiance model sweep</h1>
<p>{len(scores) - 1} of {len(TRIALS)} new trials complete. Every trial uses the same 8,192 objects,
architecture, and seed. Each score averages three novel views for each of eight unseen objects.
This cohort is used to select settings. A fresh cohort would measure generalization after selection.</p>
<p>Ranked by silhouette IoU when the autoencoder receives the full 3D field.</p>
<table><tr><th>Run</th><th>Change from 111</th><th>Full-field IoU ↑</th><th>Field wins vs 111</th>
<th>Single-image IoU ↑</th><th>Single-image RGB error ↓</th></tr>{''.join(ranked)}</table>
{"<h2>Remaining trials</h2><ul>" + "".join(status) + "</ul>" if status else ""}
{''.join(details)}</main></html>'''
    pending = OUT / 'index.pending'
    pending.write_text(page, encoding='utf-8')
    pending.replace(OUT / 'index.html')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial', type=int, choices=TRIALS, help=argparse.SUPPRESS)
    parser.add_argument('--report-only', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--initialize', action='store_true', help='Write the report without starting training')
    args = parser.parse_args()
    if args.trial:
        run_trial(args.trial, args.report_only)
        return

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'sweep.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failures = []
        report()
        if args.initialize:
            return
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2')
        for number in TRIALS:
            if completed(number):
                print(f'{number} already complete', flush=True)
                continue
            folder = DATA / str(number)
            folder.mkdir(exist_ok=True)
            command = [sys.executable, '-u', __file__, '--trial', str(number)]
            if (folder / 'runs/latent/training.pt').is_file():
                command.append('--report-only')
            print(f'{number} {TRIALS[number][0]}', flush=True)
            with (folder / 'run.log').open('a') as log:
                report(failures, active=number)
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                        env=env, pass_fds=(lock.fileno(),))
            if result.returncode or not completed(number):
                failures.append(number)
                print(f'{number} failed. See {folder / "run.log"}', flush=True)
            report(failures)
        return int(bool(failures))


if __name__ == '__main__':
    sys.exit(main())
