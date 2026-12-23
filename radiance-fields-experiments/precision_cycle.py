"""Continue the accepted voxel/image latent model under a bounded research budget."""
import argparse
import fcntl
from html import escape
from pathlib import Path
import os
import shutil
import signal
from statistics import mean
import sys
import time

import overnight as helpers

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
OUT = DATA / 'precision-cycle'
RUNS = OUT / 'runs'
ROOT = HERE.parent


TRIALS = (
    ('Frozen voxel path; supervise image voxels every step', dict(field_steps=0, image_steps=30000, image_target_interval=1)),
    ('Balance single, pair and four-object direct voxel targets every step', dict(field_steps=0, image_steps=30000, image_target_interval=1, image_target_sampling='balanced')),
    ('Per-scene precision-weighted image Tversky loss with balanced targets', dict(field_steps=0, image_steps=30000, image_target_interval=1, image_target_sampling='balanced', image_tversky_fp=.65)),
    ('Intermediate image Tversky false-positive weight with balanced targets', dict(field_steps=0, image_steps=30000, image_target_interval=1, image_target_sampling='balanced', image_tversky_fp=.58)),
    ('Precision-weighted voxel reconstruction loss', dict(field_steps=11639, image_steps=15000, field_tversky_fp=.65)),
    ('Recover image accuracy on the precision-trained voxel decoder', dict(field_steps=0, image_steps=30000, image_target_interval=1, image_target_sampling='balanced', image_tversky_fp=.58)),
    ('Voxel decoder continuation with structured image-code mixtures', dict(field_steps=11639, image_steps=15000, field_image_code_mix=.25)),
    ('Structured image-code decoder adaptation with frozen voxel encoder', dict(field_steps=11639, image_steps=15000, field_image_code_mix=.25, field_encoder_frozen=True)),
    ('Global low-rank residual image latent correction', dict(field_steps=0, image_steps=30000, variant='grouped16_seed16_latentmix')),
    ('Reduce latent MSE weight to prioritize decoded geometry', dict(field_steps=0, image_steps=30000, image_latent_weight=.25)),
    ('Sharpen voxel opacity boundaries with local gradient supervision', dict(field_steps=11639, image_steps=15000, field_boundary_weight=.5)),
    ('Identity-initialized extra image convolution', dict(field_steps=0, image_steps=30000, variant='grouped16_seed16_imageconv')),
    ('Double direct image-supervision batch', dict(field_steps=0, image_steps=30000, image_target_batch=4)),
    ('Small source-image translations with canonical voxel targets', dict(field_steps=0, image_steps=30000, image_translation_radius=2)),
    ('Lower-rate full pipeline continuation', dict(field_steps=23278, image_steps=15000, rate=.0003)),
    ('Longer frozen-field image continuation', dict(field_steps=0, image_steps=45000, rate=.0003)),
    ('Stronger voxel false-positive penalty', dict(field_steps=11639, image_steps=15000, field_tversky_fp=.75)),
    ('Balanced per-scene image overlap loss', dict(field_steps=0, image_steps=30000, image_tversky_fp=.5)),
)


def config_from(source, updates):
    record = helpers.read(DATA / str(source) / 'provenance.json')
    architecture = record['architecture']
    config = dict(dim=record['latent_dim'], source=source, variant=architecture['variant'],
                  rate=architecture['rate'], image_target_interval=architecture.get('image_target_interval', 8),
                  image_target_batch=architecture.get('image_target_batch', 2),
                  image_tversky_fp=architecture.get('image_tversky_fp'),
                  field_tversky_fp=architecture.get('field_tversky_fp'),
                  image_translation_radius=architecture.get('image_translation_radius', 0),
                  image_latent_weight=architecture.get('image_latent_weight', 1.0),
                  field_image_code_mix=architecture.get('field_image_code_mix', 0.0),
                  image_target_sampling=architecture.get('image_target_sampling', 'uniform'),
                  field_boundary_weight=architecture.get('field_boundary_weight', 0.0),
                  field_encoder_frozen=architecture.get('field_encoder_frozen', False),
                  image_boundary_weight=architecture.get('image_boundary_weight', 0.0),
                  image_voxel_weight=architecture.get('image_voxel_weight', 1.0),
                  image_render_weight=architecture.get('image_render_weight', 1.0),
                  image_multiview_weight=architecture.get('image_multiview_weight', 0.0),
                  image_latent_noise=architecture.get('image_latent_noise', 0.0),
                  image_pre_view_weight=architecture.get('image_pre_view_weight', 0.0),
                  image_post_view_weight=architecture.get('image_post_view_weight', 0.0),
                  image_multiview_foreground=architecture.get('image_multiview_foreground', 0.0),
                  image_symmetry_weight=architecture.get('image_symmetry_weight', 0.0),
                  image_background_noise_probability=architecture.get('image_background_noise_probability', 0.0),
                  image_background_noise_strength=architecture.get('image_background_noise_strength', .1),
                  image_orbit_weight=architecture.get('image_orbit_weight', 0.0),
                  image_background_noise_diverse=architecture.get('image_background_noise_diverse', False),
                  image_depth_weight=architecture.get('image_depth_weight', 0.0))
    config.update(updates)
    return config


def link(number, description):
    for path, prefix, script in ((DATA/'index.html', '', '../'),
                                 (ROOT/'experiments/index.html', '../radiance-fields-experiments/data/', '../radiance-fields-experiments/')):
        text = path.read_text()
        anchor = next(line for line in text.splitlines() if 'Daytime latent research' in line)
        summary = f'  <li><a href="{prefix}precision-cycle/index.html">Precision research · live results</a></li>'
        entry = f'  <li><a href="{prefix}{number}/index.html">Experiment {number} · {escape(description)}</a> · <a href="{script}{number:06}.py">Python script</a></li>'
        if summary not in text:
            text = text.replace(anchor, summary + '\n' + anchor)
        if f'Experiment {number} ·' not in text:
            text = text.replace(summary, summary + '\n' + entry)
        path.write_text(text)


def prepare(number, description, config):
    recipe = HERE / f'{number:06}.py'
    if recipe.exists():
        raise FileExistsError(recipe)
    recipe.write_text(f'''"""Experiment {number}: {description}."""
from functools import partial
from daytime_image_teacher import build_model as build, train

CONFIG = {config!r}
build_model = partial(build, variant=CONFIG['variant'])

if __name__ == '__main__':
    train({number}, **CONFIG)
''')
    folder = DATA / str(number)
    folder.mkdir(exist_ok=True)
    (folder/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><h1>{number} · {escape(description)}</h1><p>Training.</p><a href="../precision-cycle/index.html">Precision research</a>')
    link(number, description)


def report(state):
    rows = []
    for row in state['rows']:
        metrics = row.get('metrics', {})
        values = ''.join(f'<td>{metrics[key]:.2%}</td>' if key in metrics else '<td>—</td>' for key in
                         ('field_voxel_iou', 'image_voxel_iou', 'field_voxel_precision', 'image_voxel_precision',
                          'field_voxel_recall', 'image_voxel_recall', 'field_silhouette_iou', 'image_silhouette_iou',
                          'field_rgb_error', 'image_rgb_error'))
        rows.append(f'<tr><th><a href="../{row["number"]}/index.html">{row["number"]}</a></th><td>{row.get("source", "—")}</td>'
                    f'<td>{escape(row["description"])}</td>{values}<td>{escape(row["status"])}</td></tr>')
    deadline = time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime(state['deadline']))
    page = f'''<!doctype html><meta charset="utf-8"><title>Voxel and image precision research</title>
<style>body{{background:#f1f1f1}}main{{max-width:1200px;margin:auto}}table{{border-collapse:collapse}}td,th{{text-align:left;padding:.5rem;border-bottom:1px solid #ccc}}.scroll{{overflow:auto}}</style>
<main><h1>Voxel and image precision research</h1><p><a href="../index.html">Experiments</a> · <a href="state.json">Structured results</a> · <a href="research-summary.html">Supplementary research evidence</a> · <a href="../154/inference-diagnostics.html">154 inference diagnostics</a></p>
<p>Deadline {deadline}. Status {escape(state['status'])}. Accepted local viewer {state['accepted']}. Free disk {shutil.disk_usage(ROOT).free/2**30:.1f} GiB.</p>
<p>All candidates use the accepted 32,768-value architecture, shared dataset and canonical held-out benchmark. Frozen-field trials verify that the entire voxel encoder and decoder remain byte-identical through image training. Prompt groups are scored for information.</p>
<div class="scroll"><table><tr><th>Experiment</th><th>Parent</th><th>Change</th><th>Voxel IoU</th><th>Image IoU</th><th>Voxel precision</th><th>Image precision</th><th>Voxel recall</th><th>Image recall</th><th>Voxel silhouette</th><th>Image silhouette</th><th>Voxel RGB error</th><th>Image RGB error</th><th>Status</th></tr>{''.join(rows)}</table></div></main>'''
    helpers.write(OUT/'state.json', state)
    pending = OUT/'index.pending'
    pending.write_text(page)
    pending.replace(OUT/'index.html')
    request = ROOT/'.moontasks/reviews/requested/random_research-precision-cycle.md'
    request.write_text(f'''---
task: 3d-latents-820e51da-3ab9-413b-b4e7-d3aefe47b707
repo: .
---
research: continue voxel and image latent precision experiments

Compare direct voxel supervision frequency, image-only continuation, and precision-weighted overlap losses from the latest accepted checkpoint. Record canonical and held-out prompt results, and verify exported viewer parity before local promotion. Current accepted experiment: {state['accepted']}. Status: {state['status']}.
''')


def run_script(script, args, logfile, deadline, maximum=None):
    return helpers.run([sys.executable, '-u', str(HERE/script), *map(str, args)], RUNS/logfile,
                       deadline, max_seconds=maximum)


def measured_metrics(number):
    result = helpers.metrics(number)
    folder = DATA/str(number)
    scores = helpers.read(folder/'voxel-scores.json')
    scenes = [scene for group in scores.values() for scene in group.values()]
    for route in ('Field', 'Image'):
        for metric in ('voxel_precision', 'voxel_recall'):
            if all(metric in scene[route] for scene in scenes):
                result[f'{route.lower()}_{metric}'] = mean(scene[route][metric] for scene in scenes)
    if (folder/'opacity-calibration.json').exists():
        calibrated = helpers.read(folder/'opacity-calibration.json')['summary']
        for route in ('Field', 'Image'):
            for metric in ('precision', 'recall'):
                result.setdefault(f'{route.lower()}_voxel_{metric}', calibrated[route]['held_out_baseline'][metric])
    return result


def finish(state, row):
    from daytime_accept import assessment

    number = row['number']
    deadline = state['deadline']
    folder = DATA/str(number)
    record = helpers.read(folder/'provenance.json')
    row['metrics'] = measured_metrics(number)
    if 'field_voxel_precision' not in row['metrics']:
        row['status'] = 'Measuring voxel precision and recall'
        report(state)
        row['precision_result'] = run_script('opacity_calibration.py', [number], f'precision-{number}.log', deadline, 5*60)
        if row['precision_result'] == 0:
            row['metrics'] = measured_metrics(number)
    row['minutes'] = (record['field_training_seconds'] + record['image_training_seconds'])/60
    row['status'] = 'Scoring prompts'
    report(state)
    row['prompt_result'] = run_script('daytime_prompt_metrics.py', [number], f'prompt-{number}.log', deadline, 25*60)
    if row['prompt_result'] != 0 or not (folder/'prompt-rmse.json').exists():
        row['status'] = 'Training complete; prompt evaluation incomplete'
        report(state)
        return
    result = assessment(number, state['accepted'])
    helpers.write(folder/'held-out-acceptance.json', result)
    row['assessment'] = result
    if result['passed']:
        row['status'] = 'Verifying exported viewer weights'
        report(state)
        exported = run_script('overnight_candidate.py', [number], f'export-{number}.log', deadline, 5*60)
        parity = (run_script('check_precision_viewer.py', [number], f'viewer-{number}.log', deadline, 5*60)
                  if exported == 0 else 'export failed')
        row['viewer_verification'] = parity
        if parity != 0:
            row['status'] = 'Quality gate passed; viewer verification incomplete'
            report(state)
            return
    result_code = run_script('daytime_accept.py', [number, state['accepted']], f'accept-{number}.log', deadline, 5*60)
    if result_code == 0 and result['passed'] and helpers.current_viewer() == number:
        state['accepted'] = number
        row['status'] = 'Accepted and promoted locally'
    elif result_code == 0 and not result['passed']:
        row['status'] = 'Completed; acceptance gate failed'
    else:
        row['status'] = 'Completed; promotion unresolved'
    if result_code == 0:
        row['pruned_bytes'] = helpers.prune(number, state['accepted'])
    report(state)


def main(deadline, first, retry_last=False, resume_completed=None):
    OUT.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    accepted = helpers.current_viewer()
    state_path = OUT/'state.json'
    if state_path.exists():
        state = helpers.read(state_path)
        assert state['accepted'] == accepted and state['deadline'] == deadline
        state['status'] = 'Running'
    else:
        state = dict(deadline=deadline, status='Running', accepted=accepted, rows=[
            dict(number=accepted, description='Accepted baseline at start', metrics=measured_metrics(accepted), status='Reference')])
        if first != accepted:
            record = helpers.read(DATA/str(first)/'provenance.json')
            row = dict(number=first, source=record['parent_experiment'], description='More frequent direct image voxel supervision', status='Evaluating')
            state['rows'].append(row)
            link(first, row['description'])
            finish(state, row)
    if retry_last:
        row = state['rows'][-1]
        if not row['status'].startswith('Training stopped'):
            raise RuntimeError('The last experiment is not a stopped training trial')
        number = row['number']
        row['retries'] = row.get('retries', 0) + 1
        row['status'] = 'Retrying training'
        report(state)
        result = run_script(f'{number:06}.py', [], f'train-{number}.log', deadline, 150*60)
        if result != 0:
            row['status'] = f'Training stopped ({result})'
            state['status'] = 'Training error; inspect the log before continuing'
            report(state)
            return
        finish(state, row)
    if resume_completed is not None:
        row = state['rows'][-1]
        if row['number'] != resume_completed or row['status'] not in ('Training', 'Retrying training'):
            raise RuntimeError('Completed orphaned trial does not match the last training row')
        folder = DATA/str(resume_completed)
        for artifact in ('provenance.json', 'voxel-scores.json', 'index.html'):
            if not (folder/artifact).is_file():
                raise RuntimeError(f'Completed trial is missing {artifact}')
        finish(state, row)
    report(state)
    completed = {r['number'] for r in state['rows']}
    next_number = max(first + 1, max(completed) + 1)
    plan_path = OUT/'plan.json'
    if not plan_path.exists():
        helpers.write(plan_path, [{'description': description, 'updates': updates} for description, updates in TRIALS])
    while time.time() + 20*60 < deadline:
        source = state['accepted']
        trial_index = next_number - first - 1
        plan = helpers.read(plan_path)
        if trial_index < len(plan):
            description, updates = plan[trial_index]['description'], dict(plan[trial_index]['updates'])
        else:
            field = trial_index % 2 == 0
            description = 'Lower-rate continuation of the latest accepted model'
            updates = dict(field_steps=11639 if field else 0, image_steps=15000, rate=.0002)
        if time.time() + 60*60 > deadline:
            updates['field_steps'] = 0
            updates['image_steps'] = min(updates['image_steps'], 15000)
            description += ' (short remaining-budget image continuation)'
        config = config_from(source, updates)
        if shutil.disk_usage(ROOT).free < 4*2**30:
            state['status'] = 'Disk capacity prevents another checkpoint and latent cache'
            report(state)
            return
        prepare(next_number, description, config)
        row = dict(number=next_number, source=source, description=description, config=config, status='Training')
        state['rows'].append(row)
        report(state)
        result = run_script(f'{next_number:06}.py', [], f'train-{next_number}.log', deadline, 150*60)
        if result == 0:
            finish(state, row)
        else:
            row['status'] = f'Training stopped ({result})'
            report(state)
            if result == 'deadline':
                break
            if result != 'timeout':
                state['status'] = 'Training error; inspect the log before continuing'
                report(state)
                return
        next_number += 1
    state['status'] = 'Research window closed or insufficient time for another evaluated trial'
    report(state)


def wait_for_first(pid, deadline, number):
    proc = Path(f'/proc/{pid}/stat')
    try:
        initial = proc.read_text().rsplit(')', 1)[1].split()[19]
    except FileNotFoundError:
        initial = None

    def running():
        try:
            fields = proc.read_text().rsplit(')', 1)[1].split()
        except FileNotFoundError:
            return False
        return initial is not None and fields[0] != 'Z' and fields[19] == initial

    while running() and time.time() < deadline - 10:
        time.sleep(min(10, max(0, deadline-10-time.time())))
    if running():
        if os.getpgid(pid) != pid:
            raise RuntimeError('Orphaned trial does not have its own process group')
        os.killpg(pid, signal.SIGTERM)
        time.sleep(3)
        if running():
            os.killpg(pid, signal.SIGKILL)
        raise RuntimeError(f'Experiment {number} exhausted the research deadline')
    folder = DATA/str(number)
    for name in ('provenance.json', 'voxel-scores.json', 'index.html'):
        if not (folder/name).is_file():
            raise RuntimeError(f'Experiment {number} stopped before writing {name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('deadline', type=float)
    parser.add_argument('--first', type=int, default=155)
    parser.add_argument('--wait-pid', type=int)
    parser.add_argument('--wait-number', type=int)
    parser.add_argument('--retry-last', action='store_true')
    parser.add_argument('--resume-completed', type=int)
    args = parser.parse_args()
    if args.wait_pid:
        wait_for_first(args.wait_pid, args.deadline, args.wait_number or args.first)
    OUT.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    with (RUNS/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.deadline, args.first, args.retry_last, args.resume_completed)
