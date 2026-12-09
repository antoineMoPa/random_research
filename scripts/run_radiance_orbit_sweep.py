"""Run the eight-stage orbit-input mix study from accepted Experiment 67."""
import csv
import os
from pathlib import Path
import signal
import subprocess

from run_radiance_angle_sweep import (DATA, EXPERIMENTS, FLAGS, artifact, cleanup, prepare_notebook,
                                     read, recover_pipeline, run, save_report, scores_ready)
from radiance_cycle.final_preview import update_unseen_field_report


BASELINE = 67
STEPS = 650
PERCENTAGES = (23, 31, 39, 47, 55, 63, 71, 79)
STAGES = dict(enumerate(PERCENTAGES, BASELINE + 1))
SUITES = (('varied-angles', '--varied-angles'), ('degraded-source', '--degraded-source'),
          ('model-orbit', '--model-orbits'))
DESTINATION = DATA / 'orbit-mix-sweep'


def resilient_run(*args):
    for attempt in range(4):
        try:
            run(*args)
            return
        except subprocess.CalledProcessError as error:
            if attempt == 3 or error.returncode not in (-signal.SIGTERM, 128 + signal.SIGTERM):
                raise
            print(f'Resuming interrupted {args[0]} phase.', flush=True)


def plot_progress():
    import matplotlib.pyplot as plt

    rows = []
    fixed_inputs = None
    for n, mix in STAGES.items():
        folder = DATA / str(n)
        if not (folder / 'index.html').is_file() or not all(scores_ready(folder, prefix) for prefix, _ in SUITES):
            break
        orbit = read(folder / 'model-orbit-image-to-3d-scores.json')
        fixed_inputs = fixed_inputs or orbit['input_sha256']
        if orbit['source_experiment'] != BASELINE or orbit['input_sha256'] != fixed_inputs:
            raise ValueError(f'Experiment {n} used different orbit benchmark images')
        clean = read(folder / 'varied-angles-image-to-3d-scores.json')
        accepted = read(folder / 'quality-gate.json')['passed']
        points = ((BASELINE, 100 * 97 / STEPS, True), (n, mix, accepted)) if n == BASELINE + 1 else ((n, mix, accepted),)
        for candidate, percent, passed in points:
            for cohort, label in (('seen', 'Known'), ('unseen', 'Unseen')):
                metrics = clean['summary'][cohort][str(candidate)]['canonical']
                cameras = orbit['summary'][cohort][str(candidate)]
                values = dict(experiment=candidate, orbit_input_percent=percent, accepted=passed, cohort=label,
                              clean_rgb=metrics['novel_rgb_rmse'], clean_silhouette=metrics['novel_silhouette_iou'],
                              clean_surface_voxel_iou=metrics.get('surface_voxel_iou'))
                for name, metric in (('orbit_rgb', 'novel_rgb_rmse'), ('orbit_silhouette', 'novel_silhouette_iou')):
                    values[name] = (cameras['reference_orbit'][metric] + 2 * cameras['other_orbit_angles'][metric]) / 3
                rows.append(values)
    if not rows:
        return
    DESTINATION.mkdir(parents=True, exist_ok=True)
    with (DESTINATION / 'scores.csv.tmp').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (DESTINATION / 'scores.csv.tmp').replace(DESTINATION / 'scores.csv')

    figure = plt.figure(figsize=(10.8, 8.8), layout='constrained')
    grid = figure.add_gridspec(3, 2, height_ratios=(1, 1, 0.8))
    first = figure.add_subplot(grid[0, 0])
    axes = [first, *(figure.add_subplot(grid[row, column], sharex=first)
                     for row, column in ((0, 1), (1, 0), (1, 1)))]
    figure.suptitle('Reconstruction quality as the share of orbit inputs rises', fontsize=15)
    for axis, key, title in zip(axes, ('orbit_silhouette', 'orbit_rgb', 'clean_silhouette', 'clean_rgb'),
            ('Recycled renders · silhouette overlap ↑', 'Recycled renders · novel-view RGB error ↓',
             'Clean reference images · silhouette overlap ↑', 'Clean reference images · novel-view RGB error ↓')):
        for cohort, color, marker in (('Known', '#23568e', 'o'), ('Unseen', '#ad4b29', 's')):
            subset = [row for row in rows if row['cohort'] == cohort]
            x = [row['orbit_input_percent'] for row in subset]
            y = [row[key] for row in subset]
            axis.plot(x, y, marker=marker, color=color, label=cohort)
            for row in subset:
                if not row['accepted']:
                    axis.scatter(row['orbit_input_percent'], row[key], marker='x', color='#2c2c2c', zorder=4)
        axis.set_title(title, fontsize=11)
        axis.grid(alpha=0.25)
        axis.set_xticks([15, *PERCENTAGES])
        axis.tick_params(labelbottom=False)
    first.legend(frameon=False)
    voxel_axis = figure.add_subplot(grid[2, :], sharex=first)
    unseen = [row for row in rows if row['cohort'] == 'Unseen']
    voxel_axis.plot([row['orbit_input_percent'] for row in unseen], [row['clean_surface_voxel_iou'] for row in unseen],
                    color='#ad4b29', marker='s')
    for row in unseen:
        if not row['accepted']:
            voxel_axis.scatter(row['orbit_input_percent'], row['clean_surface_voxel_iou'], marker='x', color='#2c2c2c', zorder=4)
    voxel_axis.set_title('Unseen objects from clean reference images · surface voxel IoU ↑', fontsize=11)
    voxel_axis.grid(alpha=0.25)
    figure.supxlabel('Training image batches using a model-rendered input (%)\n'
                     'Frozen Experiment 67 renders the orbit inputs from text for known objects and from images for unseen objects.',
                     fontsize=10)
    staged = DESTINATION / 'performance.tmp.png'
    figure.savefig(staged, dpi=170)
    plt.close(figure)
    staged.replace(DESTINATION / 'performance.png')


def main():
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/radiance-gpu-matplotlib')
    anchor = read(artifact(BASELINE, 'provenance.json'))
    parent = BASELINE
    for number, percent in STAGES.items():
        out = DATA / str(number)
        provenance = out / 'provenance.json'
        parent_record = read(artifact(parent, 'provenance.json'))
        arguments = (str(number), '--parent', str(parent), '--steps', str(STEPS), '--learning-rate',
                     str(anchor['learning_rate']), *FLAGS, '--angle-growth-round', '4', '--multiview-mix', '15',
                     '--degrade-source-images', '--train-orbit-sources', '--orbit-source-percent', str(percent),
                     '--orbit-source-experiment', str(BASELINE))
        if not provenance.is_file():
            print(f'Experiment {number} from {parent}, target orbit-input share {percent}%.', flush=True)
            prepare_notebook(number, (
                f'# Experiment {number} · {percent}% orbit-render inputs\n\n'
                f'Continue accepted Experiment {parent} for {STEPS} steps. '
                f'Use frozen Experiment {BASELINE} orbit renders on {STEPS * percent // 100} image batches. '
                'Keep the same source degradation mix and clean mesh supervision. One in four remaining mesh batches uses framing augmentation.\n\n'
                'Evaluate the same frozen orbit renders and mesh-rendered prompts on eight known and eight unseen objects. '
                'The unknown-object orbits start from a single clean mesh image.\n\n'
                '[Sweep graph](data/orbit-mix-sweep/performance.png) · [Sweep scores](data/orbit-mix-sweep/scores.csv)\n\n'
                f"```bash\nscripts/run_radiance_gpu.sh {' '.join(arguments)}\n```"
            ), parent_record['object_count'])
            resilient_run('scripts/run_radiance_gpu.py', *arguments, '--fit-only')

        record = read(provenance)
        orbit = record['orbit_sources']
        gate = read(out / 'quality-gate.json')
        assert record['parent_experiment'] == parent and orbit['training_percent'] == percent
        assert orbit['source_checkpoint_sha256'] == anchor['checkpoint_sha256']
        assert len(gate['prompts']) == 4 and gate['passed'] == record['quality_accepted']
        if not (out / 'index.html').is_file() or not all(scores_ready(out, prefix) for prefix, _ in SUITES):
            for prefix, flag in SUITES:
                if not scores_ready(out, prefix) or (prefix == 'varied-angles' and not (out / 'unseen-field-reconstruction.webp').is_file()):
                    resilient_run('-m', 'radiance_cycle.pose_evaluation', str(number), '--device', 'cuda', flag)
            if not all((out / f'pipeline-preview.{ext}').is_file() for ext in ('html', 'webp')):
                recover_pipeline(number, record)
            update_unseen_field_report(out / 'pipeline-preview.html')
            save_report(number, record['object_count'])
        plot_progress()
        viewer = EXPERIMENTS / 'model-viewer/published/local-weights.json'
        if record['quality_accepted']:
            parent = number
            if read(viewer)['experiment'] < number:
                run('radiance-fields-experiments/model-viewer/export.py')
        if number < max(STAGES) and read(viewer)['experiment'] <= number:
            cleanup(number, record, pinned=(BASELINE,))
    cleanup(number, record, extra_prune=(BASELINE,))
    print(f'Completed {len(STAGES)} experiments. Sweep graph: {DESTINATION / "performance.png"}', flush=True)


if __name__ == '__main__':
    main()
