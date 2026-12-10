"""Compare random-camera silhouette losses with a matched zero-camera run."""
import csv
import os

from run_radiance_angle_sweep import (DATA, EXPERIMENTS, FLAGS, artifact, cleanup, prepare_notebook,
                                     read, recover_pipeline, run, save_report, scores_ready)
from run_radiance_orbit_sweep import SUITES, resilient_run
from radiance_cycle.final_preview import update_unseen_field_report


ANCHOR = 77
STEPS = 650
TRIALS = dict(enumerate((0, 1, 2, 4), ANCHOR + 1))
OUTPUT = DATA / 'silhouette-camera-sweep'


def plot_progress():
    import matplotlib.pyplot as plt

    results = []
    for number, cameras in TRIALS.items():
        folder = DATA / str(number)
        if not (folder / 'index.html').is_file():
            break
        mesh = read(folder / 'varied-angles-image-to-3d-scores.json')['summary']
        orbit = read(folder / 'model-orbit-image-to-3d-scores.json')['summary']
        passed = read(folder / 'quality-gate.json')['passed']
        for cohort in ('seen', 'unseen'):
            clean = mesh[cohort][str(number)]['canonical']
            roundtrip = orbit[cohort][str(number)]
            scores = dict(experiment=number, cameras=cameras, cohort=cohort, accepted=passed,
                clean_silhouette_iou=clean['novel_silhouette_iou'], clean_background_opacity=clean['background_opacity'],
                clean_surface_voxel_iou=clean.get('surface_voxel_iou'), clean_rgb_rmse=clean['novel_rgb_rmse'])
            for metric in ('novel_silhouette_iou', 'background_opacity', 'novel_rgb_rmse'):
                scores[f'orbit_{metric}'] = (roundtrip['reference_orbit'][metric] + 2 * roundtrip['other_orbit_angles'][metric]) / 3
            results.append(scores)
    if not results:
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT / 'scores.tmp.csv'
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    temporary.replace(OUTPUT / 'scores.csv')

    figure, axes = plt.subplots(2, 2, figsize=(10.5, 6.6), layout='constrained', sharex=True)
    panels = [('clean_silhouette_iou', 'Clean images · silhouette IoU ↑'),
              ('orbit_novel_silhouette_iou', 'Recycled renders · silhouette IoU ↑'),
              ('clean_surface_voxel_iou', 'Clean images · surface voxel IoU ↑'),
              ('orbit_background_opacity', 'Recycled renders · background opacity ↓')]
    for axis, (metric, title) in zip(axes.flat, panels):
        for cohort, label, color in (('seen', 'Known', '#225991'), ('unseen', 'Unseen', '#b14b31')):
            rows = [row for row in results if row['cohort'] == cohort and row[metric] is not None]
            if rows:
                axis.plot([row['cameras'] for row in rows], [row[metric] for row in rows], 'o-', label=label, color=color)
                for row in rows:
                    if not row['accepted']:
                        axis.scatter(row['cameras'], row[metric], color='black', marker='x', zorder=3)
        axis.set_title(title)
        axis.set_xticks(list(TRIALS.values()))
        axis.set_xlim(-0.12, 4.12)
        axis.grid(alpha=0.25)
    axes[0, 0].legend(frameon=False)
    figure.suptitle('Reconstruction with randomly sampled silhouette supervision')
    figure.supxlabel('Random training cameras per update · 0 is the matched control')
    staged = OUTPUT / 'performance.tmp.png'
    figure.savefig(staged, dpi=170)
    plt.close(figure)
    staged.replace(OUTPUT / 'performance.png')


def main():
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/radiance-gpu-matplotlib')
    anchor = read(artifact(ANCHOR, 'provenance.json'))
    initializer = read(artifact(75, 'provenance.json'))
    assert anchor['quality_accepted'] and anchor['config']['denoiser_width']
    assert anchor['dataset_sha256'] == initializer['dataset_sha256']
    for number, cameras in TRIALS.items():
        out = DATA / str(number)
        provenance = out / 'provenance.json'
        args = (str(number), '--parent', str(ANCHOR), '--steps', str(STEPS), '--learning-rate',
                str(initializer['learning_rate']), *FLAGS, '--angle-growth-round', '4', '--multiview-mix', '15',
                '--degrade-source-images', '--train-orbit-sources', '--orbit-source-percent', '79',
                '--orbit-source-experiment', str(ANCHOR), '--strip-denoisers', '--silhouette-cameras', str(cameras))
        if not provenance.is_file():
            print(f'Experiment {number}: {cameras} randomly sampled silhouette cameras.', flush=True)
            prepare_notebook(number, (
                f'# Experiment {number} · {cameras} sampled silhouette cameras\n\n'
                f'Run {STEPS} additional updates from Experiment 75’s unchanged base weights carried by Experiment {ANCHOR}. '
                'Start Adam fresh at the original learning rate. Keep the same dataset, source degradation, generated inputs, and voxel loss.\n\n'
                'Use one source image. Sample the same four training objects and camera stream across all camera counts. '
                'Render the clean, pose-matched voxel target as the opacity reference. Average the loss across sampled cameras. '
                'The zero-camera run uses the original objectives.\n\n'
                '[Sweep graph](data/silhouette-camera-sweep/performance.png) · [Sweep scores](data/silhouette-camera-sweep/scores.csv)\n\n'
                f"```bash\nscripts/run_radiance_gpu.sh {' '.join(args)}\n```"
            ), anchor['object_count'])
            resilient_run('scripts/run_radiance_gpu.py', *args, '--fit-only')
        record = read(provenance)
        gate = read(out / 'quality-gate.json')
        assert record['parent_experiment'] == ANCHOR and record['silhouette_training']['cameras'] == cameras
        assert record['strip_denoisers'] and not record['config']['denoiser_width']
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
        if gate['passed'] and read(viewer)['experiment'] < number:
            run('radiance-fields-experiments/model-viewer/export.py')
        if number == max(TRIALS):
            cleanup(number, record, extra_prune=(ANCHOR,))
        elif read(viewer)['experiment'] <= number:
            cleanup(number, record, pinned=(ANCHOR,))
    print(f'Completed {len(TRIALS)} camera-count experiments. Graph: {OUTPUT / "performance.png"}', flush=True)


if __name__ == '__main__':
    main()
