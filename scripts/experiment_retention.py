"""Publish a completed reusable experiment and preserve its evidence."""
import argparse
import base64
import html
import mimetypes
import re
import json
import shutil
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
PROJECT_DATA = {
    'radiance-fields': ROOT / 'radiance-fields-experiments/data',
    'image-radiance-fields': ROOT / 'image-radiance-fields-experiments/data',
    '3d-latents': ROOT / 'data/3d-latents',
}


def project_data(project):
    """Stable data root for a notebook project, including its existing report URLs."""
    return PROJECT_DATA[project]


def prune_compact_checkpoints(folder, *, keep=()):
    """Discard completed compact weights after a window, retaining its best and last two."""
    accepted = json.loads((folder.parent.parent / 'baseline/provenance.json').read_text())
    active = accepted['compact_model']['stage']
    completed = {
        int(path.name.split('-')[1]) for path in folder.glob('stage-*-benchmark.json')
        if re.fullmatch(r'stage-\d+-benchmark\.json', path.name)
        and (folder / path.name.replace('-benchmark.json', '-recipe.json')).is_file()
    }
    completed_weights = [
        stage for stage in sorted(completed)
        if (folder / f'stage-{stage}-inference.pt').is_file()
    ]
    retained = {active, *keep, *completed_weights[-2:]}
    removed = []
    for path in sorted(folder.glob('stage-*.pt')):
        match = re.fullmatch(r'stage-(\d+)(-step-\d+)?(-inference)?\.pt', path.name)
        if match is None:
            continue
        stage = int(match[1])
        if stage not in completed or (stage in retained and not match[2] and match[3]):
            continue
        # Never remove the only resumable checkpoint for an unfinished candidate.
        if stage in retained and not (folder / f'stage-{stage}-inference.pt').is_file():
            continue
        path.unlink()
        removed.append(path.name)
    return removed


def prune_intermediates(folder):
    """Only discard regenerated intermediate activations after report completion."""
    for path in folder.rglob('intermediates.pt'):
        path.unlink()


def storage_inventory():
    """Account for allocated disk blocks once, including hard-linked datasets."""
    seen = set()
    extra = {
        'radiance-fields': (
            ROOT / 'data/radiance-field-streamed',
            ROOT / 'radiance-fields-experiments/model-viewer/published',
        ),
        'image-radiance-fields': (
            ROOT / 'data/image-field-catalog', ROOT / 'data/image-field-native',
        ),
    }
    projects = {**PROJECT_DATA, 'shared-datasets': ROOT / 'data/trellis-500k'}
    extra['shared-datasets'] = (ROOT / 'data/sources',)
    for project, root in projects.items():
        categories = dict(datasets=0, caches=0, checkpoints=0, reports=0, other=0)
        for location in (root, *extra.get(project, ())):
            for path in location.rglob('*'):
                if not path.is_file() or path.is_symlink():
                    continue
                stat = path.stat()
                inode = stat.st_dev, stat.st_ino
                if inode in seen:
                    continue
                seen.add(inode)
                relative = path.relative_to(location)
                if (location != root and location.parent == ROOT / 'data') or project == 'shared-datasets':
                    category = 'datasets'
                elif any(part.startswith('.rolling-') for part in relative.parts):
                    category = 'caches'
                elif (path.name in ('dataset.pt', 'source-poses.pt')
                      or path.suffix in ('.npz', '.npy', '.zst')):
                    category = 'datasets'
                elif path.suffix in ('.pt', '.pth', '.ckpt', '.bin', '.safetensors'):
                    category = 'checkpoints'
                elif path.suffix in ('.html', '.webp', '.png', '.jpg', '.jpeg', '.json', '.jsonl'):
                    category = 'reports'
                else:
                    category = 'other'
                categories[category] += stat.st_blocks * 512
        yield project, root, categories


def prune_optional_radiance_cache():
    """Drop recreatable large caches used only by the older parent/mesh trials."""
    folder = project_data('radiance-fields') / '.rolling-novel-cache'
    removed = []
    for name in ('codes.npy', 'codes-ready.npy', 'mesh-views.npy'):
        path = folder / name
        if path.is_file():
            path.unlink()
            removed.append(name)
    return removed


def prune_unreferenced_viewer_exports():
    """Discard regenerated local exports that no viewer manifest uses."""
    folder=project_data("radiance-fields").parent/"model-viewer/published"
    relative=folder.relative_to(ROOT)
    tracked=subprocess.run(["git","ls-files","-z","--",str(relative)],cwd=ROOT,
                           check=True,capture_output=True).stdout.split(b"\0")
    tracked={path.decode() for path in tracked if path}
    manifests=[path.read_text() for path in folder.glob("*.json")]
    removed=[]
    for path in folder.glob("*.bin"):
        if not re.fullmatch(r"[0-9a-f]{64}\.bin",path.name):
            continue
        if str(path.relative_to(ROOT)) in tracked or any(path.stem in value for value in manifests):
            continue
        path.unlink()
        removed.append(path.name)
    return removed


def reset_experiment(folder):
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)


def publish_experiment(folder, report_name, *, accepted=False):
    base = folder.parent
    evidence = {
        path.relative_to(folder).as_posix(): json.loads(path.read_text())
        for path in sorted(folder.rglob('*.json'))
        if path.name in ('recipe.json', 'scores.json', 'edge_steps.json')
    }
    record = {'time': time.time(), 'quality_accepted': accepted, 'evidence': evidence}
    log = base / 'experiment-log.jsonl'
    with log.open('a') as stream:
        stream.write(json.dumps(record) + '\n')
    (folder / 'index.html').write_text(
        f'<!doctype html><meta charset="utf-8"><h1>Experiment</h1>'
        f'<p><a href="{report_name}">Standard report</a> · '
        '<a href="../experiment-log.html">Experiment log</a></p>'
    )
    (folder / 'retention.json').write_text(json.dumps({
        'checkpoint_available': any(folder.rglob('checkpoint.pt')),
        'quality_accepted': accepted,
    }))
    if accepted:
        baseline = base / 'baseline'
        pending = base / '.baseline-pending'
        if pending.exists():
            shutil.rmtree(pending)
        shutil.copytree(folder, pending)
        (pending / 'index.html').write_text(
            (pending / 'index.html').read_text().replace('<h1>Experiment</h1>', '<h1>Accepted baseline</h1>'))
        if baseline.exists():
            shutil.rmtree(baseline)
        pending.rename(baseline)
    publish_latest(folder, report_name)
    prune_intermediates(folder)
    if accepted:
        prune_intermediates(baseline)
    rows = []
    for i, line in enumerate(log.read_text().splitlines()):
        entry = json.loads(line)
        if 'experiment' in entry:
            number = entry['experiment']
            links = ' · '.join(
                f'<a href="{html.escape(path, quote=True)}">{html.escape(Path(path).name)}</a>'
                for path in entry.get('evidence', []))
            label = f'Experiment {number}'
        else:
            number = f'rolling-{i}'
            label = time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(entry['time']))
            links = '<details><summary>Recipe and scores</summary><pre>' + html.escape(
                json.dumps(entry['evidence'], indent=2)) + '</pre></details>'
        decision = entry.get('quality_accepted')
        status = 'Accepted' if decision is True else 'Rejected' if decision is False else 'Recorded'
        rows.append(f'<li id="experiment-{number}">{label} · {status} · {links}</li>')
    (base / 'experiment-log.html').write_text(
        '<!doctype html><meta charset="utf-8"><title>Experiment log</title>'
        '<h1>Experiment log</h1><p><a href="latest.html">Latest report</a> · '
        '<a href="baseline/index.html">Baseline</a> · <a href="experiment-log.jsonl">JSONL</a></p>'
        '<ul>' + ''.join(reversed(rows)) + '</ul>')

def publish_latest(folder, report_name):
    report = (folder / report_name).read_text()
    def replace(match):
        attribute, quote, value = match.groups()
        path = folder / value
        if not path.is_file():
            return match[0]
        mime = mimetypes.guess_type(path.name)[0] or ''
        if mime.startswith('image/'):
            encoded = base64.b64encode(path.read_bytes()).decode()
            value = f'data:{mime};base64,{encoded}'
        else:
            value = f'experiment/{value}'
        return f'{attribute}={quote}{value}{quote}'
    report = re.sub(r"""(src|href)=(["'])([^"']+)\2""", replace, report)
    if not report.lstrip().lower().startswith('<!doctype'):
        report = '<!doctype html><meta charset="utf-8">' + report
    (folder.parent / 'latest.html').write_text(report)


def main():
    parser = argparse.ArgumentParser(description='Inspect notebook project artifact storage.')
    parser.add_argument('--prune-compact', action='store_true',
                        help='Prune completed compact checkpoints after every research window')
    parser.add_argument('--prune-optional-cache', action='store_true',
                        help='Discard optional parent codes and mesh rasters when training is idle')
    parser.add_argument('--prune-viewer-exports', action='store_true',
                        help='Discard unreferenced local viewer exports')
    parser.add_argument('--keep-stage', type=int, action='append', default=[])
    args = parser.parse_args()
    if args.prune_compact:
        folder = project_data('radiance-fields') / 'experiment/compact-latent'
        removed = prune_compact_checkpoints(folder, keep=args.keep_stage)
        print(f'Pruned {len(removed)} compact checkpoint files')
    if args.prune_optional_cache:
        print("Pruned optional caches:", prune_optional_radiance_cache())
    if args.prune_viewer_exports:
        print("Pruned viewer exports:",prune_unreferenced_viewer_exports())
    for project, root, categories in storage_inventory():
        detail = ', '.join(f'{name} {size / 1e9:.2f} GB' for name, size in categories.items())
        print(f'{project}: {sum(categories.values()) / 1e9:.2f} GB ({detail}) — {root.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
