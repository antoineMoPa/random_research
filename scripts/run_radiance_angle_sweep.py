"""Sweep source angles or multiview corruption until the frozen quality gate fails."""
import argparse
import filecmp
import hashlib
from itertools import count
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import signal
import time

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / 'radiance-fields-experiments'
DATA = EXPERIMENTS / 'data'
BASELINE = 58
STEPS = 1728
FLAGS = (
    '--preserve-dataset', '--match-image-rotation', '--expand-image-poses', '--image-deformations',
    '--broad-deformation-waves', '--deformation-replay-steps', '216', '--patterned-backgrounds',
    '--short-prompts', '--normalize-framing',
)
SUITES = (
    ('patterned-background', '--patterned-backgrounds'),
    ('broad-wave', '--wave-sweep'),
    ('framing', '--framing'),
    ('varied-angles', '--varied-angles'),
)
sys.path.insert(0, str(DATA))

from radiance_cycle.image_pose import angle_growth_recipe
from radiance_cycle.multiview_corruption import recipe as corruption_recipe
from radiance_cycle.reporting import unseen_field_rows


def read(path):
    return json.loads(path.read_text())


def run(*args):
    env = dict(os.environ, PYTHONPATH=str(DATA), MPLBACKEND='Agg', MPLCONFIGDIR='/tmp/radiance-gpu-matplotlib')
    subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)


def artifact(number, name):
    return DATA / str(number) / name


def scores_ready(out, prefix):
    return all((out / f'{prefix}-{suffix}').is_file() for suffix in (
        'image-to-3d-scores.json', 'image-to-3d-preview.webp', 'image-to-multiview-preview.webp'))


def prepare_notebook(number, source, object_count):
    path = EXPERIMENTS / f'{number:06}.ipynb'
    if path.exists():
        notebook = nb.read(path, 4)
        if notebook.metadata.radiance_experiment.get('number') != number:
            raise ValueError(f'Notebook already assigned to another experiment: {path}')
    else:
        notebook = nb.read(EXPERIMENTS / f'{number - 1:06}.ipynb', 4)
    notebook.cells = [nb.v4.new_markdown_cell(source)]
    notebook.metadata.radiance_experiment = dict(
        number=number, object_count=object_count, status='draft', locked=False, quality_criterion='mean')
    nb.write(notebook, path)


def pipeline_table_cell(number, object_count):
    report = artifact(number, 'pipeline-preview.html')
    page = report.read_text(encoding='utf-8') if report.is_file() else ''
    images = [artifact(number, 'pipeline-preview.webp'), *(
        path for path in sorted((DATA / str(number)).glob('pipeline-preview-[0-9][0-9][0-9].webp'))
        if f'src="{path.name}"' in page
    )]
    figures = '\n\n'.join(
        f'<img src="data/{number}/{path.name}" loading="lazy" decoding="async" '
        f'alt="Full radiance pipeline table, part {index} of {len(images)}.">'
        for index, path in enumerate(images, 1))
    return nb.v4.new_markdown_cell(
        f'## Full radiance pipeline\n\n'
        f'[Open the full-resolution report](data/{number}/pipeline-preview.html)\n\n'
        f'{figures}',
        metadata={'tags': ['full-pipeline-preview']},
    )


def save_report(number, object_count):
    out = DATA / str(number)
    gate = read(out / 'quality-gate.json')
    comparison = read(out / 'relative-quality-gate.json')['mean_rmse_delta']
    angle = read(out / 'varied-angles-image-to-3d-scores.json')
    parent = angle['parent']
    path = EXPERIMENTS / f'{number:06}.ipynb'
    notebook = nb.read(path, 4)
    notebook.metadata.radiance_experiment.update(status='complete', locked=True,
                                                object_count=object_count, quality_accepted=gate['passed'])
    rows = [
        '## Quality gate', '', f"**{'Passed' if gate['passed'] else 'Failed'}**", '',
        '| Prompt group | Mean RGB error | Limit | Change from parent |', '| --- | ---: | ---: | ---: |',
    ]
    for group, values in gate['prompts'].items():
        label = 'Original description' if group == 'canonical' else group.replace('_', ' ').capitalize()
        rows.append(f"| {label} | {values['mean_rmse']:.5f} | {values['mean_limit']:.5f} | {comparison[group]:+.5f} |")
    rows.extend([
        '', '## Held-out camera angles', '',
        'Both models see the same independent images. Each angle band has yaw, pitch, and roll examples. '
        'Targets follow the input rotation. Lower RGB error and higher silhouette overlap are better.', '',
        '| Objects | Source angles | Novel-view RGB error | Silhouette overlap |', '| --- | --- | ---: | ---: |',
    ])
    for cohort, models in angle['summary'].items():
        for key, label in [('canonical', 'Reference view'), ('moderate_angles', '20°–35°'), ('wide_angles', '40°–70°')]:
            old, new = (models[str(n)][key] for n in (parent, number))
            rgb = ' → '.join(f"{row['novel_rgb_rmse']:.4f}" for row in (old, new))
            shape = ' → '.join(f"{row['novel_silhouette_iou']:.4f}" for row in (old, new))
            rows.append(f"| {cohort.replace('_', ' ').capitalize()} | {label} | {rgb} | {shape} |")
    links = [
        ('Quality gate', 'quality-gate.json'), ('Parent comparison', 'relative-quality-gate.json'),
        ('Short prompts', 'short-prompt-scores.json'), ('Camera angles', 'varied-angles-image-to-3d-scores.json'),
        ('View predictions', 'varied-angles-image-to-multiview-preview.webp'), ('Full pipeline', 'pipeline-preview.html'),
        ('Recipe and provenance', 'provenance.json'),
    ]
    rows.extend(['', ' · '.join(f'[{label}](data/{number}/{name})' for label, name in links), '',
                 f'<img src="data/{number}/varied-angles-image-to-3d-preview.webp" alt="Held-out views with varied angles.">'])
    corruption_path = out / 'corrupted-multiview-scores.json'
    if corruption_path.is_file():
        results = read(corruption_path)['summary']
        rows.extend(['', '## Field reconstruction from held-out six-view inputs', '',
                     'The parent and candidate receive identical atlas tiles. Lower RGB error and higher silhouette overlap are better.', '',
                     '| Input | Novel-view RGB error | Silhouette overlap |', '| --- | ---: | ---: |'])
        for condition, label in (('clean', 'Clean'), ('wrong_camera', 'Wrong camera'),
                                 ('mixed_object', 'Mixed objects'), ('noise', 'Noisy tiles')):
            old, new = (results[str(n)][condition] for n in (parent, number))
            rows.append(f"| {label} | {old['novel_rgb_rmse']:.4f} → {new['novel_rgb_rmse']:.4f} | "
                        f"{old['novel_silhouette_iou']:.4f} → {new['novel_silhouette_iou']:.4f} |")
        rows.extend(['', f'[Per-object scores](data/{number}/corrupted-multiview-scores.json)'])
    source_path = out / 'degraded-source-image-to-3d-scores.json'
    if source_path.is_file():
        results = read(source_path)['summary']['unseen']
        rows.extend(['', '## Single-image reconstruction on eight held-out objects', '',
                     'Both models receive the same single image for each condition. The mesh views and field targets stay clean.', '',
                     '| Source image | Six-view RGB error | Novel-view RGB error | Novel silhouette overlap |',
                     '| --- | ---: | ---: | ---: |'])
        labels = {'clean': 'Clean', 'overlay': '10% object overlay', 'white_noise': 'White noise',
                  'rough_edge': 'Rough alpha edge', 'occlusion': 'Partial occlusion', 'blur': 'Blur',
                  'compression': 'Compression and color quantization', 'overlay_noise': 'Object overlay and noise'}
        for condition, label in labels.items():
            old, new = (results[str(n)][condition] for n in (parent, number))
            changes = [f'{old[key]:.4f} → {new[key]:.4f}' for key in
                       ('six_view_rgb_rmse', 'novel_rgb_rmse', 'novel_silhouette_iou')]
            rows.append('| ' + ' | '.join([label, *changes]) + ' |')
        links = [('Per-object scores', source_path.name), ('Generated six-view images', 'degraded-source-image-to-multiview-preview.webp')]
        rows.extend(['', ' · '.join(f'[{label}](data/{number}/{name})' for label, name in links), '',
                     f'<img src="data/{number}/degraded-source-image-to-3d-preview.webp" alt="Reconstruction comparison from degraded source images.">'])
    orbit_path = out / 'model-orbit-image-to-3d-scores.json'
    if orbit_path.is_file():
        orbit = read(orbit_path)
        results = orbit['summary']
        generator = orbit.get('source_experiment', parent)
        rows.extend(['', '## Reconstruction from model-generated orbit renders', '',
                     f'Both models receive the same renders from frozen Experiment {generator}. The Road van uses “A van”.', '',
                     '| Objects | Source orbit | Six-view RGB error | Novel-view RGB error | Silhouette overlap |',
                     '| --- | --- | ---: | ---: | ---: |'])
        for cohort, models in results.items():
            for condition, name in (('reference_orbit', 'Default view'), ('other_orbit_angles', 'Two other views')):
                before, after = (models[str(n)][condition] for n in (parent, number))
                values = [f'{before[key]:.4f} → {after[key]:.4f}' for key in
                          ('six_view_rgb_rmse', 'novel_rgb_rmse', 'novel_silhouette_iou')]
                rows.append('| ' + ' | '.join([cohort.replace('_', ' ').capitalize(), name, *values]) + ' |')
        rows.extend(['', f'[Per-object scores](data/{number}/{orbit_path.name})', '',
                     f'<img src="data/{number}/model-orbit-image-to-3d-preview.webp" alt="Field reconstruction from parent-generated source images.">'])
    denoiser_path = out / 'denoiser-ablation-scores.json'
    if denoiser_path.is_file():
        ablation = read(denoiser_path)['summary']['unseen']
        previous_path = DATA / str(parent) / denoiser_path.name
        previous_ablation = read(previous_path)['summary']['unseen'] if previous_path.is_file() else None
        rows.extend(['', '## Denoiser ablation on eight unseen objects', '',
                     'Compare both learned residuals independently and together on identical image inputs.', '',
                     *([f'Scores are shown as Experiment {parent} → Experiment {number}.', ''] if previous_ablation else []),
                     '| Source | Denoisers | Six-view RGB error ↓ | Silhouette IoU ↑ | Surface voxel IoU ↑ | Background opacity ↓ |',
                     '| --- | --- | ---: | ---: | ---: | ---: |'])
        metrics = ('six_view_rgb_rmse', 'novel_silhouette_iou', 'surface_voxel_iou', 'background_opacity')
        for condition, source in (('orbit', 'Recycled render'), ('clean', 'Clean image')):
            for key, label in (('base', 'Off'), ('multiview', 'Multiview only'), ('voxel', 'Voxel only'), ('both', 'Both')):
                scores = ablation[key][condition]
                values = [f'{scores[metric]:.4f}' for metric in metrics]
                if previous_ablation:
                    before = previous_ablation[key][condition]
                    values = [f'{before[metric]:.4f} → {value}' for metric, value in zip(metrics, values)]
                rows.append('| ' + ' | '.join([source, label, *values]) + ' |')
        rows.extend(['', f'[Known and unseen per-object scores](data/{number}/{denoiser_path.name})', '',
                     f'<img src="data/{number}/denoiser-ablation-preview.webp" alt="Unseen-objects with each of the four denoiser settings.">'])
    notebook.cells = [notebook.cells[0], nb.v4.new_markdown_cell('\n'.join(rows)),
                      pipeline_table_cell(number, object_count)]
    held_out = unseen_field_rows(out)
    if held_out:
        section = ['## Unseen-object field reconstruction', '',
                   'Both models receive the same single image for each held-out mesh. RGB and silhouette scores use three novel views. '
                   'Surface voxel IoU uses the mesh-derived grid and a fixed opacity threshold of 0.1.', '',
                   f'<img src="data/{number}/unseen-field-reconstruction.webp" alt="Source images, mesh references, and 3D field renders for the unseen objects.">', '',
                   '| Object | Novel-view foreground RGB error ↓ | Novel-view silhouette overlap ↑ | Surface voxel IoU ↑ |',
                   '| --- | ---: | ---: | ---: |']
        section.extend('| ' + ' | '.join(row) + ' |' for row in held_out)
        notebook.cells.append(nb.v4.new_markdown_cell('\n'.join(section)))
    nb.validate(notebook)
    nb.write(notebook, path)
    run('scripts/build_notebooks.py', '--only', f'radiance-fields-experiments/{number:06}.ipynb')


def recover_pipeline(number, record):
    from radiance_cycle.core import Config, Cycle
    from radiance_cycle.dataset_storage import restore_dataset
    from radiance_cycle.final_preview import standard_report_format
    import torch

    torch.set_num_threads(4)
    config = Config.from_dict(record['config'])
    model = Cycle(config)
    checkpoint = torch.load(artifact(number, record['checkpoint']), weights_only=True, map_location='cpu', mmap=True)
    model.load_state_dict(checkpoint['state'])
    dataset = torch.load(restore_dataset(artifact(number, f'runs/width{config.width}/dataset.pt'), record['dataset_sha256']), weights_only=True,
                         map_location='cpu', mmap=True)
    standard_report_format(model, dataset, artifact(number, 'pipeline-preview.html'),
                           title=f'Experiment {number} · Full radiance pipeline')


def cleanup(number, record, *, pinned=(), extra_prune=()):
    viewer = EXPERIMENTS / 'model-viewer'
    digest = record['checkpoint_sha256']
    cache = viewer / 'models' / digest
    published = viewer / 'published' / f'{digest}.bin'
    if (cache / 'weights.bin').is_file() and published.is_file() and filecmp.cmp(cache / 'weights.bin', published, shallow=False):
        (cache / 'weights.bin').unlink()
        (cache / 'weights.json').unlink()
        cache.rmdir()
    accepted = {}
    for n in range(43, number + 1):
        p = read(artifact(n, 'provenance.json'))
        if p['quality_accepted']:
            accepted[n] = (p, read(artifact(n, 'quality-gate.json'))['prompts'])
    shared = set.intersection(*(set(groups['canonical']['objects']) for _, groups in accepted.values()))
    if not shared:
        raise ValueError('No shared quality-gate entries for checkpoint retention')
    best = min(accepted, key=lambda n: mean(
        row['objects'][name]['rmse'] for row in accepted[n][1].values() for name in sorted(shared)))
    latest = max(accepted)
    keep = {artifact(n, accepted[n][0]['checkpoint']) for n in (latest, best, *pinned)}
    for path in keep:
        with path.open('rb') as handle:
            n = int(path.relative_to(DATA).parts[0])
            if hashlib.file_digest(handle, 'sha256').hexdigest() != accepted[n][0]['checkpoint_sha256']:
                raise ValueError(f'Checkpoint hash mismatch: {path}')
    if read(viewer / 'published/local-weights.json')['experiment'] != latest:
        raise ValueError('Local viewer does not point to the latest accepted model')
    for n in {*accepted, number - 1, number, record['parent_experiment'], *extra_prune}:
        p = read(artifact(n, 'provenance.json'))
        path = artifact(n, p['checkpoint'])
        recovery = path.parent.parent / 'time-limit.pt'
        for file in (path, recovery):
            if file in keep or not file.is_file():
                continue
            if file.is_symlink() or not (DATA / str(n) / 'index.html').is_file():
                raise ValueError(f'Cannot prune {file}')
            relative = file.relative_to(ROOT)
            if subprocess.run(['git', 'check-ignore', '-q', '--', str(relative)], cwd=ROOT).returncode != 0:
                raise ValueError(f'Cannot prune a checkpoint managed by Git: {relative}')
            file.unlink()
    names = str(latest) if latest == best else f'{latest} and {best}'
    print(f'Retained checkpoint selection {names} on {len(shared)} shared entries.', flush=True)


def launch_flags(source, deadline):
    if deadline is None:
        return ()
    if source.is_file():
        if read(source)['started_at_epoch'] >= deadline:
            raise ValueError(f'Experiment already started after the launch cutoff: {source}')
        return ()
    if time.time() >= deadline:
        raise TimeoutError('The camera-angle sweep launch cutoff has passed.')
    return ('--launch-deadline', str(deadline))


def main(launch_deadline=None, *, multiview_sweep=False):
    baseline = 62 if multiview_sweep else BASELINE
    steps = 650 if multiview_sweep else STEPS
    for number in count(baseline + 1):
        out = DATA / str(number)
        parent = read(artifact(number - 1, 'provenance.json'))
        provenance = out / 'provenance.json'
        angle_round = 4 if multiview_sweep else number - baseline
        pose_recipe = angle_growth_recipe(angle_round)
        command = (
            'scripts/run_radiance_gpu.py', str(number), '--parent', str(number - 1),
            '--steps', str(steps), '--learning-rate', str(parent['learning_rate']),
            *FLAGS, '--angle-growth-round', str(angle_round),
        )
        if multiview_sweep:
            percent = 5 * (number - baseline)
            if percent > 100:
                print('Multiview mix reached 100%. Stopping the sweep.', flush=True)
                return
            corruption = corruption_recipe(percent)
            command += ('--multiview-mix', str(percent))
            title = 'Robustness to corrupted multiview inputs'
            change = (
                f'Corrupt {percent}% of six-view inputs to the field decoder during training. '
                'Randomly select one or two camera tiles in each chosen input and substitute tiles from the wrong camera, '
                'mix in a different object, or add pixel noise. The field target still matches the original object. '
                'Keep the parent’s camera-angle recipe.'
            )
        else:
            previous = parent['image_pose']
            title = 'Broader camera angles'
            change = (
                f"Increase poses per object from {previous['perturbed_views_per_object']} to "
                f"{pose_recipe['perturbed_views_per_object']} and the angle bound from "
                f"{previous['max_angle_degrees']:.3g}° to {pose_recipe['max_angle_degrees']:.3g}° around the reference view. "
                'Keep earlier poses and add independent views farther from the reference view, within valid camera limits.'
            )
        if not provenance.is_file():
            source = out / 'runs' / f"width{parent['config']['width']}" / 'source.json'
            try:
                launch_flags(source, launch_deadline)
            except TimeoutError:
                print(f'Launch cutoff reached before Experiment {number}. Stopping the sweep.', flush=True)
                return
            notebook_source = (
                f'# Experiment {number} · {title}\n\n'
                f"Continue Experiment {number - 1} with {parent['object_count']} entries. {change}\n\n"
                f"Train for {steps:,} steps at {parent['learning_rate']}. Keep the dataset, model size, "
                'source backgrounds, framing examples, deformation settings, and short prompts.\n\n'
                f"```bash\nscripts/run_radiance_gpu.sh {' '.join(command[1:])}\n```"
            )
            prepare_notebook(number, notebook_source, parent['object_count'])
            for attempt in range(3):
                try:
                    run(*command, *launch_flags(source, launch_deadline))
                    break
                except TimeoutError:
                    print(f'Launch cutoff reached before Experiment {number}. Stopping the sweep.', flush=True)
                    return
                except subprocess.CalledProcessError as error:
                    if launch_deadline is not None and time.time() >= launch_deadline and not source.is_file():
                        print(f'Launch cutoff reached before Experiment {number} began training. Stopping the sweep.',
                              flush=True)
                        return
                    if error.returncode not in (-signal.SIGTERM, 128 + signal.SIGTERM):
                        raise
                    if provenance.is_file():
                        break
                    if attempt == 2:
                        raise
                    print(f'Resuming interrupted Experiment {number}.', flush=True)
        record = read(provenance)
        if record['image_pose'] != pose_recipe or record['parent_experiment'] != number - 1:
            raise ValueError(f'Experiment {number} belongs to a different continuation')
        if multiview_sweep and record.get('multiview_corruption') != corruption:
            raise ValueError(f'Experiment {number} has a different multiview recipe')
        gate = read(out / 'quality-gate.json')
        groups = gate['prompts']
        required = {'canonical', 'held_out_1', 'held_out_2', 'held_out_3'}
        measured = all(row['mean_rmse'] <= row['mean_limit']
                       or math.isclose(row['mean_rmse'], row['mean_limit'], rel_tol=1e-12)
                       for row in groups.values())
        if set(groups) != required or record['quality_accepted'] != gate['passed'] or gate['passed'] != measured:
            raise ValueError(f'Experiment {number} has inconsistent quality evidence')
        corruption_ready = (out / 'corrupted-multiview-scores.json').is_file()
        complete = ((out / 'index.html').is_file() and all(scores_ready(out, prefix) for prefix, _ in SUITES)
                    and (not multiview_sweep or corruption_ready))
        if not complete:
            if not all((out / f'pipeline-preview.{ext}').is_file() for ext in ('html', 'webp')):
                recover_pipeline(number, record)
            for prefix, flag in SUITES:
                if not scores_ready(out, prefix):
                    run('-m', 'radiance_cycle.pose_evaluation', str(number), '--device', 'cuda', flag)
            if multiview_sweep and not corruption_ready:
                run('-m', 'radiance_cycle.pose_evaluation', str(number), '--device', 'cuda', '--corrupted-multiview')
            save_report(number, record['object_count'])
        if record['quality_accepted'] and artifact(number, record['checkpoint']).is_file():
            later = artifact(number + 1, 'provenance.json').is_file()
            if not later:
                run('radiance-fields-experiments/model-viewer/export.py')
                cleanup(number, record)
        if not record['quality_accepted']:
            cleanup(number, record)
            print(f'Experiment {number} failed the frozen quality gate. Stopping the sweep.', flush=True)
            return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch-deadline', type=int, help='UTC epoch seconds for the new experiment cutoff')
    parser.add_argument('--multiview-sweep', action='store_true', help='Increase the field decoder corruption mix from Experiment 62')
    args = parser.parse_args()
    main(args.launch_deadline, multiview_sweep=args.multiview_sweep)
