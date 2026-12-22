"""Publish a completed reusable experiment and preserve its evidence."""
import base64
import html
import mimetypes
import re
import json
import shutil
import time
from pathlib import Path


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
