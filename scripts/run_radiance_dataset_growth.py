"""Run one 8% dataset expansion from the most recent accepted model."""
import argparse
import math
import os
import signal
import shutil
import subprocess
import time

from run_radiance_angle_sweep import (DATA, EXPERIMENTS, FLAGS, cleanup, prepare_notebook,
                                      read, recover_pipeline, run, save_report, scores_ready)
from run_radiance_orbit_sweep import SUITES
from radiance_cycle.final_preview import update_unseen_field_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number', type=int)
    parser.add_argument('--parent', type=int, required=True)
    parser.add_argument('--objects', nargs='+', required=True)
    parser.add_argument('--deadline', type=int, required=True, help='Hard stop as UTC epoch seconds')
    parser.add_argument('--learning-rate', type=float, help='Retry an increment with this learning rate')
    args = parser.parse_args()
    remaining = args.deadline - time.time()
    if remaining <= 0:
        raise TimeoutError('The hard stop has passed')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Hard stop reached')))
    signal.alarm(math.ceil(remaining))
    os.environ['RADIANCE_TRAINING_DEADLINE'] = str(args.deadline)
    parent = read(DATA / str(args.parent) / 'provenance.json')
    if not parent['quality_accepted']:
        raise ValueError('Dataset growth must start from an accepted checkpoint')
    increment = math.ceil(parent['object_count'] * 0.08)
    if len(args.objects) != increment or len(set(args.objects)) != increment:
        raise ValueError(f'Expected {increment} distinct new entries for an 8% increase')
    steps = math.ceil(1000 * (parent['object_count'] + increment) / 88)
    learning_rate = args.learning_rate if args.learning_rate is not None else parent['learning_rate']
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('Learning rate must be positive and finite')
    number, out = args.number, DATA / str(args.number)
    flags = [flag for flag in FLAGS if flag != '--preserve-dataset']
    command = (str(number), '--parent', str(args.parent), '--steps', str(steps), '--learning-rate',
               str(learning_rate), '--batch-size', '8', '--focus-new-meshes', *flags, '--angle-growth-round', '4',
               '--multiview-mix', '15', '--degrade-source-images', '--train-orbit-sources',
               '--orbit-source-percent', '79', '--silhouette-cameras', '4',
               '--add-objects', *args.objects, '--launch-deadline', str(args.deadline), '--fit-only')
    if not (out / 'provenance.json').exists():
        prepare_notebook(number, (
            f'# Experiment {number} · Expand the object dataset by 8%\n\n'
            f'Start from accepted Experiment {args.parent}, adding {increment} meshes to its '
            f'{parent["object_count"]} existing entries. Keep model size fixed; train the full '
            f'model for {steps:,} random batches of eight at learning rate {learning_rate:g} '
            'with inherited augmentations and four random-camera '
            'silhouette targets. The frozen parent supplies recycled training images for existing entries; '
            'new objects appear in mesh-image batches, comprising half of each such batch.\n\n'
            f'Added asset IDs: {", ".join(args.objects)}. '
            '[Mesh sources, authors and licenses](data/radiance_cycle/trellis-assets.json).\n\n'
            f'```bash\nscripts/run_radiance_gpu.sh {" ".join(command)}\n```'
        ), parent['object_count'] + increment)
        run('scripts/run_radiance_gpu.py', *command)
    record = read(out / 'provenance.json')
    gate = read(out / 'quality-gate.json')
    if (record['parent_experiment'] != args.parent or record['object_count'] != parent['object_count'] + increment
            or record['parameters'] != parent['parameters'] or gate['passed'] != record['quality_accepted']):
        raise ValueError('Completed experiment does not match the growth recipe')
    for prefix, flag in SUITES:
        if not scores_ready(out, prefix):
            run('-m', 'radiance_cycle.pose_evaluation', str(number), '--device', 'cuda', flag)
    if not all((out / f'pipeline-preview.{extension}').is_file() for extension in ('html', 'webp')):
        recover_pipeline(number, record)
    update_unseen_field_report(out / 'pipeline-preview.html')
    save_report(number, record['object_count'])
    if gate['passed']:
        run('radiance-fields-experiments/model-viewer/export.py')
    cleanup(number, record)
    # This diagnostic library is deterministically rebuilt from the retained
    # dataset and held-out variant IDs; the published report contains its scores.
    cache = out / 'runs' / f"width{record['config']['width']}" / 'composition-targets.pt'
    if cache.is_file():
        if cache.is_symlink() or subprocess.run(['git', 'check-ignore', '-q', '--', str(cache)],
                                               cwd=EXPERIMENTS.parent).returncode:
            raise ValueError(f'Cannot prune diagnostic cache: {cache}')
        cache.unlink()
    if shutil.disk_usage(DATA).free < 8 * 1024**3:
        run('scripts/archive_radiance_datasets.py', '--older-than', str(number))
    print(f'Experiment {number}: {"accepted" if gate["passed"] else "rejected"}', flush=True)


if __name__ == '__main__':
    main()
