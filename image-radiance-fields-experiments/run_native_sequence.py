"""Run the resolution ablations in order after the 2,001-object baseline."""
import json
import subprocess
import sys
import time

from experiment import HERE, ROOT
from grow import completed_runs, prune_checkpoints

STAGES = (
    (233, 2001, 32, 256, 8),
    (234, 2001, 64, 256, 6),
    (235, 2001, 128, 256, 8),
    (236, 4096, 128, 256, 0),
)


def wait_for(path, deadline):
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Timed out waiting for {path.relative_to(ROOT)}')
        time.sleep(15)


def main():
    deadline = time.monotonic() + 8 * 3600
    for number, count, output, input_side, width in STAGES:
        directory = HERE / 'data' / f'{number:06d}'
        progress = directory / 'training-progress.pt'
        artifacts = ('scores.json', 'recipe.json', 'standard_report_format.html',
                     'seen-comparison.png', 'unseen-comparison.png')
        if (HERE / f'{number:06d}.ipynb').is_file() and all((directory / name).is_file() for name in artifacts):
            progress.unlink(missing_ok=True)
            continue
        if directory.exists() and not progress.is_file():
            raise FileExistsError(f'Inspect the previous attempt at experiment {number} before resuming')
        parent = HERE / 'data' / f'{number - 1:06d}'
        dataset = ROOT / 'data/image-field-native' / f'dataset-{count}.pt'
        print(f'Waiting for experiment {number - 1} and the {count}-object native corpus', flush=True)
        wait_for(parent / 'scores.json', deadline)
        wait_for(dataset, deadline)
        checkpoint = parent / 'checkpoint.pt'
        recipe = json.loads((parent / 'recipe.json').read_text())
        growth = ['--output-grow', str(width), '--output-side', str(output),
                  '--input-side', str(input_side), '--interpolate-opacity'] if width else ['--tune-output-refinement']
        command = [
            sys.executable, '-u', str(HERE / 'experiment.py'),
            '--number', str(number), '--count', str(count), '--device', 'cuda',
            '--steps', str(recipe['steps']), '--batch-size', str(recipe['batch_size']),
            '--parent', str(checkpoint.relative_to(ROOT)), '--source-dataset', str(dataset.relative_to(ROOT)),
            '--freeze-parent', '--sequence-control', '--average-tail', *growth,
        ]
        for key in ('seed', 'learning_rate', 'render_weight', 'source_weight', 'field_weight',
                    'silhouette_area_weight', 'soft_iou_weight', 'ray_profile_weight', 'pool_opacity_fraction',
                    'shape_margin_weight', 'pose_probability', 'matte_probability',
                    'patterned_background_probability', 'source_degradation_probability'):
            command.extend((f'--{key.replace("_", "-")}', str(recipe[key])))
        if recipe['pool_field_target']:
            command.append('--pool-field-target')
        print(f'Experiment {number} · {count} objects · {input_side}px → {output}³', flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    prune_checkpoints(completed_runs())


if __name__ == '__main__':
    main()
