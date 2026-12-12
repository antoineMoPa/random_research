"""Compare silhouette-gap stopping with the same continuation run at a fixed budget."""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRIALS = ((237, 'fixed'), (238, 'early'))
PARENT = HERE / 'data/000235'
VALIDATION_CATALOG = ROOT / 'data/image-field-native/dataset-4096.pt'
PREREQUISITE = ROOT / 'radiance-fields-experiments/data/99/index.html'
RECIPE_KEYS = (
    'steps', 'batch_size', 'seed', 'learning_rate', 'render_weight', 'source_weight',
    'field_weight', 'silhouette_weight', 'silhouette_area_weight', 'soft_iou_weight',
    'ray_profile_weight', 'pool_opacity_fraction', 'shape_margin_weight', 'pose_probability',
    'matte_probability', 'patterned_background_probability', 'source_degradation_probability',
)


def trial_command(number, mode, recipe):
    command = [
        sys.executable, '-u', str(HERE / 'experiment.py'), '--number', str(number),
        '--count', str(len(recipe['training_objects'])), '--device', 'cuda',
        '--parent', str((PARENT / 'checkpoint.pt').relative_to(ROOT)),
        '--source-dataset', recipe['source_dataset'], '--sequence-control',
        '--freeze-parent', '--tune-output-refinement', '--overfit-study', mode,
        '--overfit-validation-source', str(VALIDATION_CATALOG.relative_to(ROOT)),
    ]
    for key in RECIPE_KEYS:
        command.extend((f'--{key.replace("_", "-")}', str(recipe[key])))
    if recipe['pool_field_target']:
        command.append('--pool-field-target')
    return command


def main():
    print('Waiting for original-cycle Experiment 99 before starting both early-stopping trials', flush=True)
    deadline = time.monotonic() + 12 * 3600
    while not PREREQUISITE.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError('Original-cycle Experiment 99 did not export its report')
        time.sleep(15)

    recipe = json.loads((PARENT / 'recipe.json').read_text())
    for number, mode in TRIALS:
        directory = HERE / 'data' / f'{number:06d}'
        report = directory / 'standard_report_format.html'
        notebook = HERE / f'{number:06d}.ipynb'
        if notebook.is_file() and report.is_file() and (directory / 'scores.json').is_file():
            continue
        print(f'Experiment {number} · {mode} silhouette-gap trial', flush=True)
        subprocess.run(trial_command(number, mode, recipe), cwd=ROOT, check=True)

    from grow import completed_runs, prune_checkpoints

    prune_checkpoints(completed_runs())


if __name__ == '__main__':
    main()
