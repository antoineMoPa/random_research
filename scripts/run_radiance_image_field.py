"""Run the spatial skip and the queued direct field experiment."""
import os

from run_radiance_angle_sweep import (DATA, EXPERIMENTS, FLAGS, cleanup, prepare_notebook,
                                     read, recover_pipeline, run, save_report, scores_ready)
from run_radiance_orbit_sweep import SUITES, resilient_run
from radiance_cycle.final_preview import update_unseen_field_report


STEPS = 1000
ORBIT_GENERATOR = 77


def main():
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/radiance-gpu-matplotlib')
    parent = 81
    for number, mode in ((82, 'skip'), (83, 'direct')):
        out = DATA / str(number)
        provenance = out / 'provenance.json'
        previous = read(DATA / str(parent) / 'provenance.json')
        args = (str(number), '--parent', str(parent), '--steps', str(STEPS), '--learning-rate', '0.0003',
                *FLAGS, '--angle-growth-round', '4', '--multiview-mix', '15', '--degrade-source-images',
                '--train-orbit-sources', '--orbit-source-percent', '79', '--orbit-source-experiment', str(ORBIT_GENERATOR),
                '--silhouette-cameras', '4', '--image-field', mode)
        if not provenance.is_file():
            title = 'Pixel-aligned image skip' if mode == 'skip' else 'Direct image-to-field reconstruction'
            description = ('Keep the frozen six-view path and learn a spatial correction to its voxel field.' if mode == 'skip' else
                           'Drop both learned multiview stages. Form a coarse 3D field from the source features, '
                           'then use the pixel-aligned path to refine it. Six-view comparisons show renders of that field.')
            prepare_notebook(number, (
                f'# Experiment {number} · {title}\n\n'
                f'Start from accepted Experiment {parent}. {description} '
                f'Train the new image-field path for {STEPS:,} steps at 0.0003 on the original training entries. '
                'Keep inherited stages frozen.\n\n'
                'Project source RGB and local features onto voxel rays. Teach visible depth and opacity using clean '
                'mesh-derived voxel targets. Use aligned source renders, the existing noise mix, and four random silhouette cameras.\n\n'
                f"```bash\nscripts/run_radiance_gpu.sh {' '.join(args)}\n```"
            ), previous['object_count'])
            print(f'Experiment {number} · {title}', flush=True)
            resilient_run('scripts/run_radiance_gpu.py', *args, '--fit-only')
        record = read(provenance)
        gate = read(out / 'quality-gate.json')
        assert record['parent_experiment'] == parent and record['config']['image_field'] == mode
        assert len(gate['prompts']) == 4 and gate['passed'] == record['quality_accepted']
        if not (out / 'index.html').is_file() or not all(scores_ready(out, prefix) for prefix, _ in SUITES):
            for prefix, flag in SUITES:
                if not scores_ready(out, prefix) or (prefix == 'varied-angles' and not (out / 'unseen-field-reconstruction.webp').is_file()):
                    resilient_run('-m', 'radiance_cycle.pose_evaluation', str(number), '--device', 'cuda', flag)
            if not all((out / f'pipeline-preview.{ext}').is_file() for ext in ('html', 'webp')):
                recover_pipeline(number, record)
            update_unseen_field_report(out / 'pipeline-preview.html')
            save_report(number, record['object_count'])
        viewer = EXPERIMENTS / 'model-viewer/published/local-weights.json'
        if gate['passed']:
            parent = number
            if read(viewer)['experiment'] < number:
                run('radiance-fields-experiments/model-viewer/export.py')
        if number == 83:
            cleanup(number, record, extra_prune=(ORBIT_GENERATOR,))
        elif read(viewer)['experiment'] <= number:
            cleanup(number, record, pinned=(ORBIT_GENERATOR,))
    print('Completed both image-to-field experiments.', flush=True)


if __name__ == '__main__':
    main()
