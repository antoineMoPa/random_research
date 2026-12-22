"""Reuse one experiment and accepted baseline, recording every trial in one append-only log."""
import argparse
import base64
import fcntl
import hashlib
from html import escape
from importlib import import_module, reload
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
from tempfile import NamedTemporaryFile
import time

import overnight as helpers
import rolling_plan
from precision_cycle import config_from, measured_metrics

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
CANDIDATE = DATA / 'experiment'
BASELINE = DATA / 'baseline'
LOG = DATA / 'experiment-log.jsonl'
REPORT = DATA / 'experiment-log.html'
LATEST = DATA / 'latest.html'
PUBLISHED = helpers.PUBLISHED
NEXT = DATA / '.baseline-next'
PREVIOUS = DATA / '.baseline-previous'
PENDING_MANIFEST = PUBLISHED / '.baseline-next.json'



def read_log():
    if not LOG.exists():
        return []
    with LOG.open() as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        return [json.loads(line) for line in stream if line.strip()]


def append(event):
    event = dict(time=time.time(), **event)
    with LOG.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(event, separators=(',', ':')) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    report()


def report():
    rows = []
    events = read_log()
    completed = [event for event in events if event['event']=='finished']
    accepted = [event for event in completed if event.get('status')=='Accepted and promoted locally']
    for event in events:
        if event['event'] not in ('baseline', 'started', 'finished', 'interrupted', 'diagnostic', 'window_complete'):
            continue
        metrics = event.get('metrics', {})
        keys = ('field_voxel_iou', 'field_voxel_precision', 'image_voxel_iou', 'image_voxel_precision')
        values = ''.join(f'<td>{metrics[key]:.2%}</td>' if key in metrics else '<td>—</td>' for key in keys)
        fresh = event.get('evidence', {}).get('fresh-precision', {}).get('summary', {})
        for route in ('Field', 'Image'):
            scores = fresh.get(route, {}).get('baseline', {})
            values += f'<td>{scores["iou"]:.2%} / {scores["precision"]:.2%}</td>' if scores else '<td>—</td>'
        details = event.get('description', '')
        status = event.get('status', event['event'])
        rows.append(f'<tr><td>{time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(event["time"]))}</td>'
                    f'<td>{escape(details)}</td>{values}<td>{escape(status)}</td></tr>')
    current = helpers.read(BASELINE/'provenance.json') if BASELINE.exists() else {}
    operating = next((event for event in reversed(events)
                      if event.get('description')=='Seen-selected precision operating points with retained recall'
                      and event.get('checkpoint_sha256')==current.get('checkpoint_sha256')), None)
    operating_table = ''
    if operating:
        cells = []
        for route in ('Field','Image'):
            for point in operating[route]:
                values = ''.join(f'<td>{point[cohort][metric]:.2%}</td>' for cohort in ('held_out','fresh')
                                 for metric in ('iou','precision','recall'))
                cells.append(f'<tr><th>{route}</th><td>{point["radius"]}</td><td>{point["threshold"]:.2f}</td>'
                             f'<td>{point["recall_floor"]:.0%}</td>{values}</tr>')
        operating_table = ('<h2>Accepted baseline inference operating points</h2><p>Threshold and one-pixel ensemble choices are selected on seen scenes under a recall constraint. The canonical gate continues to use the fixed 0.5 opacity threshold.</p>'
                           '<div class="scroll"><table><tr><th>Route</th><th>Radius</th><th>Opacity</th><th>Seen recall retained</th><th>Held-out IoU</th><th>Held-out precision</th><th>Held-out recall</th><th>Fresh IoU</th><th>Fresh precision</th><th>Fresh recall</th></tr>'
                           + ''.join(cells) + '</table></div>')
    historical = []
    for event in reversed(events):
        if event['event'] == 'historical':
            number = escape(event['experiment'])
            links = ' · '.join(f'<a href="{escape(path)}">{escape(Path(path).name)}</a>'
                               for path in event.get('evidence_paths', []))
            historical.append(f'<li id="experiment-{number}">Experiment {number} · {links}</li>')
    historical_table = '<h2>Numbered experiment evidence</h2><ul>' + ''.join(historical) + '</ul>'
    page = f'''<!doctype html><meta charset="utf-8"><title>Rolling voxel experiments</title>
<style>body{{background:#f1f1f1}}main{{max-width:1150px;margin:auto}}table{{border-collapse:collapse;width:100%}}th,td{{padding:.55rem;text-align:left;border-bottom:1px solid #ccc}}.scroll{{overflow:auto}}</style>
<main><h1>Rolling voxel experiments</h1><p><a href="latest.html">Latest completed standard report</a> · <a href="baseline/index.html">Accepted baseline</a> · <a href="experiment/index.html">Current experiment</a> · <a href="experiment-log.jsonl">Append-only evidence log</a></p>
<p>Baseline checkpoint {escape(current.get('checkpoint_sha256','pending'))[:12]}. {len(completed)} completed trials, {len(accepted)} accepted promotions. Every trial continues from the accepted baseline, and its original recipe, per-scene scores, prompt results and decision remain in the log.</p><div class="scroll"><table><tr><th>Time</th><th>Change</th><th>Voxel IoU</th><th>Voxel precision</th><th>Image IoU</th><th>Image precision</th><th>Fresh voxel IoU / precision</th><th>Fresh image IoU / precision</th><th>Result</th></tr>{''.join(rows)}</table></div>{operating_table}{historical_table}</main>'''
    with NamedTemporaryFile(mode='w', dir=DATA, prefix='.rolling-report-', delete=False) as stream:
        stream.write(page)
        path = Path(stream.name)
    path.replace(REPORT)


def review():
    root = HERE.parent/'.moontasks/reviews/requested'
    root.joinpath('random_research-rolling-precision.md').write_text('''---
task: 3d-latents-820e51da-3ab9-413b-b4e7-d3aefe47b707
repo: .
---
research: use reusable voxel experiment and accepted baseline slots

Replace numbered experiment production with a reusable candidate, baseline and append-only evidence log. Preserve the shared dataset and prompt snapshot, record each recipe and comparison, and verify worker parity before promotion. Continue precision experiments in the bounded research window.
''')


def copy_checkpoint(source, destination):
    destination.mkdir()
    for path in source.iterdir():
        if path.name in ('runs', 'run.log'):
            continue
        target = destination/path.name
        if path.is_dir():
            shutil.copytree(path, target)
        else:
            shutil.copy2(path, target)
    record = helpers.read(source/'provenance.json')
    target = destination/record['checkpoint']
    target.parent.mkdir(parents=True, exist_ok=True)
    os.link(source/record['checkpoint'], target)
    return record


def baseline_report(folder, record):
    import torch
    pipeline = import_module('000122')
    state = torch.load(folder/record['checkpoint'], weights_only=True, mmap=True, map_location='cpu')['state']
    pipeline.report(folder, 'baseline', record, helpers.read(folder/'voxel-scores.json'),
                    helpers.read(folder/'examples.json'), state)
    path = folder/'index.html'
    html = path.read_text()
    html = html.replace('<main>', '<main><p><a href="../experiment-log.html">Experiment log</a> · <a href="../../model-viewer/index.html">Accepted viewer</a></p>', 1)
    path.write_text(html)


def clean_export():
    manifest = PUBLISHED/'latent-experiment.json'
    if manifest.exists():
        key = helpers.read(manifest)['checkpoint_sha256']
        manifest.unlink()
        remove_unreferenced_binary(key)


def remove_unreferenced_binary(key):
    if not key:
        return
    if any(helpers.read(path).get('checkpoint_sha256') == key for path in PUBLISHED.glob('*.json')):
        return
    (PUBLISHED/(key+'.bin')).unlink(missing_ok=True)


def complete_promotion():
    """Complete a staged promotion, including after interruption between renames."""
    if not PENDING_MANIFEST.exists():
        return
    manifest = helpers.read(PENDING_MANIFEST)
    old_path = PUBLISHED/'latent-baseline.json'
    old_key = helpers.read(old_path)['checkpoint_sha256'] if old_path.exists() else None
    if NEXT.exists():
        if BASELINE.exists():
            assert not PREVIOUS.exists()
            BASELINE.rename(PREVIOUS)
        NEXT.rename(BASELINE)
    assert helpers.read(BASELINE/'provenance.json')['checkpoint_sha256'] == manifest['checkpoint_sha256']
    helpers.write(old_path, manifest)
    helpers.write(PUBLISHED/'recommended.json', {'experiment': 'baseline'})
    if PREVIOUS.exists():
        shutil.rmtree(PREVIOUS)
    PENDING_MANIFEST.unlink()
    clean_export()
    if old_key != manifest['checkpoint_sha256']:
        remove_unreferenced_binary(old_key)


def promote(source, manifest, description):
    assert not (NEXT.exists() or PREVIOUS.exists() or PENDING_MANIFEST.exists())
    record = copy_checkpoint(source, NEXT)
    record['experiment'] = 'baseline'
    record['accepted_description'] = description
    record.pop('baseline', None)
    helpers.write(NEXT/'provenance.json', record)
    baseline_report(NEXT, record)
    manifest = dict(manifest, experiment='baseline', experimental=False, quality_accepted=True)
    assert manifest['checkpoint_sha256'] == record['checkpoint_sha256']
    assert (PUBLISHED/(manifest['checkpoint_sha256']+'.bin')).stat().st_size == manifest['weight_bytes']
    helpers.write(PENDING_MANIFEST, manifest)
    complete_promotion()


def initialize():
    complete_promotion()
    if NEXT.exists():
        # An interrupted preparation never changes the accepted directory or manifest.
        assert not PREVIOUS.exists()
        shutil.rmtree(NEXT)
    if BASELINE.exists():
        assert helpers.current_viewer() == 'baseline'
        return
    source = helpers.current_viewer()
    assert isinstance(source, int)
    folder = DATA/str(source)
    manifest = helpers.read(PUBLISHED/f'latent-{source}.json')
    metrics = measured_metrics(source)
    promote(folder, manifest, f'Imported accepted experiment {source}')
    record = helpers.read(BASELINE/'provenance.json')
    append(dict(event='baseline', description=f'Imported accepted experiment {source}', metrics=metrics,
                provenance=record, status='Accepted baseline'))
    # The rolling baseline retains the checkpoint; the historical report and
    # published binary continue to identify the original numbered experiment.
    for number in (source, 167, 168):
        old = DATA/str(number)/'runs/latent/training.pt'
        if old.exists():
            old.unlink()
    for path, prefix in ((DATA/'index.html', ''), (HERE.parent/'experiments/index.html', '../radiance-fields-experiments/data/')):
        content = path.read_text()
        entry = f'  <li><a href="{prefix}experiment-log.html">Rolling voxel experiments</a></li>'
        if entry not in content:
            anchor = next(line for line in content.splitlines() if 'precision-cycle/index.html' in line)
            content = content.replace(anchor, entry+'\n'+anchor, 1)
        path.write_text(content.replace('Precision research · live results', 'Previous numbered precision research'))
    review()


def run_child(call, deadline, maximum=None):
    return helpers.run([sys.executable, '-u', '-c', f'import sys;sys.path.insert(0,{str(HERE)!r});{call}'],
                       CANDIDATE/'run.log', deadline, max_seconds=maximum)


def train():
    from daytime_image_teacher import train as fit
    recipe = helpers.read(CANDIDATE/'recipe.json')
    sys.argv = [sys.argv[0]]
    fit('experiment', **recipe['config'])


def artifacts():
    result = {}
    for name in ('provenance', 'voxel-scores', 'prompt-rmse', 'held-out-acceptance', 'viewer-verification', 'fresh-precision', 'opacity-calibration'):
        path = CANDIDATE/(name+'.json')
        if path.exists():
            data = helpers.read(path)
            # Full distributions remain available in the live experiment and
            # accepted baseline. Preserve compact comparison evidence in the log.
            if name == 'prompt-rmse':
                data['prompts'] = {key: {'mean_rmse': value['mean_rmse'], 'object_count': len(value['objects'])}
                                   for key, value in data['prompts'].items()}
                data['source_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            elif name == 'opacity-calibration':
                data['seen_count'] = len(data.pop('seen'))
                data['held_out_count'] = len(data.pop('held_out'))
                data['source_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            result[name] = data
    return result


def link_evidence(folder):
    path = folder/'index.html'
    if not path.exists():
        return
    page = path.read_text()
    links = [('recipe.json','Recipe'), ('provenance.json','Provenance'), ('prompt-rmse.json','Prompt scores'),
             ('held-out-acceptance.json','Quality gate'), ('fresh-precision.html','Independent precision'),
             ('opacity-calibration.json','Opacity calibration'), ('viewer-verification.json','Viewer verification')]
    items = ['<a href="../experiment-log.html">Experiment log</a>']
    items.extend(f'<a href="{name}">{label}</a>' for name, label in links if (folder/name).exists())
    if 'class="rolling-evidence"' not in page:
        path.write_text(page.replace('<main>', '<main><p class="rolling-evidence">'+' · '.join(items)+'</p>', 1))


def publish_latest(folder, description, status, trial=None):
    """Keep the existing full report and embedded images viewable during training."""
    page = (folder/'index.html').read_text()
    if '<h2>Unseen geometry</h2>' not in page or not (folder/'voxel-scores.json').exists():
        return

    def link(match):
        href = match.group(1)
        asset = folder/href
        if href.startswith('architecture/') and asset.suffix.lower() in ('.webp', '.png') and asset.is_file():
            mime = 'image/webp' if asset.suffix.lower()=='.webp' else 'image/png'
            encoded = base64.b64encode(asset.read_bytes()).decode('ascii')
            return f'href="data:{mime};base64,{encoded}" download="{escape(asset.name)}"'
        if href.startswith('../../'):
            href = href[3:]
        elif href == '../experiment-log.html':
            href = 'experiment-log.html'
        elif href.startswith('../') or href.endswith(('.json', '.html')) and '/' not in href:
            # The live slot may already belong to another trial. Its scores
            # and recipe are retained in the evidence log, not the overwritten path.
            href = 'experiment-log.jsonl'
        return f'href="{href}"'

    page = re.sub(r'href="([^"]+)"', link, page)
    checkpoint = helpers.read(folder/'provenance.json')['checkpoint_sha256']
    identity = f' · Trial {escape(trial)}' if trial else ''
    banner = f'<p>Latest completed report · {escape(description)} · {escape(status)}{identity} · Checkpoint {checkpoint[:12]}. <a href="experiment-log.html">Research log</a> · <a href="baseline/index.html">Accepted baseline</a> · <a href="experiment/index.html">Live experiment</a></p>'
    page = page.replace('<main>', '<main>'+banner, 1)
    pending = LATEST.with_suffix('.pending')
    pending.write_text(page)
    pending.replace(LATEST)


def finish(recipe, deadline):
    from daytime_accept import assessment, CRITERION
    record = helpers.read(CANDIDATE/'provenance.json')
    record.update(trial=recipe['trial'], parent_checkpoint_sha256=recipe['parent_checkpoint_sha256'])
    helpers.write(CANDIDATE/'provenance.json', record)
    publish_latest(CANDIDATE, recipe['description'], 'Canonical evaluation complete; prompt and acceptance evaluation pending', recipe['trial'])
    metrics = measured_metrics('experiment')
    prompt_path = CANDIDATE/'prompt-rmse.json'
    required_prompts = {'canonical','held_out_1','held_out_2','held_out_3'}
    existing = helpers.read(prompt_path)['prompts'] if prompt_path.exists() else {}
    if set(existing) != required_prompts:
        result = run_child("import daytime_prompt_metrics as p;p.main('experiment')", deadline, 25*60)
        if result != 0:
            return 'Prompt evaluation incomplete', metrics
    prompts = helpers.read(CANDIDATE/'prompt-rmse.json')['prompts']
    if set(prompts) != required_prompts:
        return 'Prompt evaluation incomplete', metrics
    if helpers.read(BASELINE/'provenance.json')['checkpoint_sha256'] == record['checkpoint_sha256']:
        return 'Accepted and promoted locally', metrics
    assert helpers.read(BASELINE/'provenance.json')['checkpoint_sha256'] == recipe['parent_checkpoint_sha256']
    decision = assessment('experiment','baseline')
    helpers.write(CANDIDATE/'held-out-acceptance.json', decision)
    record = helpers.read(CANDIDATE/'provenance.json')
    record.update(quality_accepted=decision['passed'], quality_criterion=CRITERION)
    helpers.write(CANDIDATE/'provenance.json', record)
    # Optional independent diagnostics use the fixed cohort and do not select models.
    if deadline-time.time()>12*60:
        run_child("import opacity_calibration as p;p.main('experiment')", deadline, 4*60)
        run_child("import fresh_precision as p;p.main('experiment')", deadline, 4*60)
    if not decision['passed']:
        return 'Completed; acceptance gate failed', metrics
    result = run_child("import overnight_candidate as p;p.main('experiment')", deadline, 5*60)
    if result == 0:
        result = run_child("import check_precision_viewer as p;p.main('experiment')", deadline, 5*60)
    if result != 0:
        record['quality_accepted'] = False
        helpers.write(CANDIDATE/'provenance.json', record)
        clean_export()
        return 'Quality gate passed; viewer verification incomplete', metrics
    manifest = helpers.read(PUBLISHED/'latent-experiment.json')
    promote(CANDIDATE, manifest, recipe['description'])
    return 'Accepted and promoted locally', metrics


def finished(recipe, status, metrics=None):
    link_evidence(CANDIDATE)
    link_evidence(BASELINE)
    publish_latest(CANDIDATE, recipe['description'], status, recipe['trial'])
    console = (CANDIDATE/'run.log').read_text(errors='replace') if (CANDIDATE/'run.log').exists() else ''
    append(dict(event='finished', **recipe, status=status, metrics=metrics or {}, evidence=artifacts(), console=console))
    review()


def wait_for_child(pid, start, deadline):
    proc = Path(f'/proc/{pid}/stat')

    def running():
        try:
            fields = proc.read_text().rsplit(')', 1)[1].split()
        except FileNotFoundError:
            return False
        return fields[0] != 'Z' and fields[19] == str(start)

    while running() and time.time() < deadline-12:
        time.sleep(min(10, max(0, deadline-12-time.time())))
    if running():
        assert os.getpgid(pid) == pid
        os.killpg(pid, signal.SIGTERM)
        time.sleep(3)
        if running():
            os.killpg(pid, signal.SIGKILL)


def main(deadline, plan_start=None):
    initialize()
    events = read_log()
    completed = {event['trial'] for event in events if event['event']=='finished'}
    if (CANDIDATE/'recipe.json').exists():
        recipe = helpers.read(CANDIDATE/'recipe.json')
        if recipe['trial'] not in completed:
            if (CANDIDATE/'provenance.json').exists() and (CANDIDATE/'voxel-scores.json').exists():
                status, metrics = finish(recipe, deadline)
                finished(recipe, status, metrics)
            else:
                finished(recipe, 'Interrupted before evaluation')
    if plan_start is None:
        plan_start = len([event for event in read_log() if event['event']=='started'])
    while time.time()+20*60 < deadline:
        trials = [event for event in read_log() if event['event']=='started']
        index = len(trials) - plan_start
        trials_plan = reload(rolling_plan).TRIALS
        description, updates = trials_plan[index % len(trials_plan)]
        updates = dict(updates)
        if time.time()+60*60 > deadline:
            if 0 < updates.get('field_steps', 0) <= 6000 and time.time()+35*60 < deadline:
                updates['image_steps'] = min(updates['image_steps'], 12000)
            elif updates.get('field_steps'):
                description = 'Short image continuation with the accepted voxel path'
                updates = dict(field_steps=0, image_steps=15000, rate=.0003)
            else:
                updates['image_steps'] = min(updates['image_steps'],15000)
        config = config_from('baseline', updates)
        if CANDIDATE.exists():
            shutil.rmtree(CANDIDATE)
        clean_export()
        if shutil.disk_usage(DATA).free < 4*2**30:
            append(dict(event='interrupted', description='Insufficient checkpoint and cache capacity', status='Stopped'))
            break
        CANDIDATE.mkdir()
        recipe = dict(trial=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+f'-{time.time_ns()%10**9:09}', description=description, config=config,
                      parent_checkpoint_sha256=helpers.read(BASELINE/'provenance.json')['checkpoint_sha256'])
        helpers.write(CANDIDATE/'recipe.json', recipe)
        (CANDIDATE/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><h1>{escape(description)}</h1><p>Training.</p><a href="../experiment-log.html">Experiment log</a>')
        append(dict(event='started', **recipe, status='Training'))
        result = run_child('import rolling_experiment as r;r.train()', deadline, 150*60)
        if result != 0:
            finished(recipe, f'Training stopped ({result})')
            if result == 'deadline':
                break
            # Failures remain in the log and the controller can test a different axis.
            continue
        status, metrics = finish(recipe, deadline)
        finished(recipe, status, metrics)
    append(dict(event='interrupted', description='Research window closed or insufficient time for another evaluated trial', status='Stopped'))
    review()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('deadline', type=float)
    parser.add_argument('--plan-start', type=int)
    parser.add_argument('--wait-pid', type=int)
    parser.add_argument('--wait-start', type=int)
    args = parser.parse_args()
    if args.wait_pid:
        if args.wait_start is None:
            parser.error('--wait-pid requires --wait-start')
        wait_for_child(args.wait_pid, args.wait_start, args.deadline)
    with (DATA/'.rolling-experiment.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.deadline, args.plan_start)
