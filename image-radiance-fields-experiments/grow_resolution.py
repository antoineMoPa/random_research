"""Train larger native images and monochrome fields against the fixed silhouette gate."""
import subprocess
import sys

from experiment import HERE, ROOT
from grow import completed_runs, prune_checkpoints


STAGES = ((96, 24, 12), (128, 32, 12), (160, 48, 8), (192, 64, 8))
# The second recipe leans more heavily on rendered silhouettes and ray profiles.
RECIPES = ((.30, .0004, 1400, False), (.10, .00032, 1750, False))


def main():
    runs = completed_runs()
    for input_side, output_side, width in STAGES:
        parent, recipe, _ = next(run for run in reversed(runs) if run[1]['quality_accepted'])
        if recipe.get('output_side', 16) >= output_side:
            continue
        recipes = (*RECIPES, (.05, .0001, 550, True)) if output_side == 64 else RECIPES
        for field_weight, learning_rate, steps, interpolate_opacity in recipes:
            if any(
                run.get('parent') == str((parent / 'checkpoint.pt').relative_to(ROOT))
                and run.get('input_side') == input_side and run.get('output_side') == output_side
                and run.get('field_weight') == field_weight and run['steps'] == steps
                and run.get('interpolate_opacity', False) == interpolate_opacity
                for _, run, _ in runs
            ):
                continue
            number = max(int(path.name) for path in (HERE / 'data').iterdir() if path.name.isdecimal()) + 1
            command = [
                sys.executable, '-u', str(HERE / 'experiment.py'),
                '--number', str(number), '--count', str(len(recipe['training_objects'])),
                '--parent', str((parent / 'checkpoint.pt').relative_to(ROOT)),
                '--source-dataset', recipe['source_dataset'],
                '--input-side', str(input_side), '--output-side', str(output_side),
                '--output-grow', str(width), '--freeze-parent', '--average-tail',
                '--steps', str(steps), '--learning-rate', str(learning_rate),
                '--field-weight', str(field_weight),
                '--render-weight', '.25' if interpolate_opacity else '.7',
                '--source-weight', '.35' if interpolate_opacity else '.65',
                '--soft-iou-weight', '.65', '--silhouette-area-weight', '.42', '--ray-profile-weight', '.5',
                '--pool-field-target', '--pool-opacity-fraction', '.25',
                '--pose-probability', '.25', '--matte-probability', '.35',
                '--patterned-background-probability', '.4', '--source-degradation-probability', '.5',
                '--shape-margin-weight', '.6',
                *(['--interpolate-opacity'] if interpolate_opacity else []),
            ]
            print(f'Experiment {number} from {parent.name} using {input_side}px to {output_side}³ '
                  f'with field weight {field_weight}', flush=True)
            subprocess.run(command, check=True, cwd=ROOT)
            runs = completed_runs()
            prune_checkpoints(runs)
            if runs[-1][1]['quality_accepted']:
                break


if __name__ == '__main__':
    main()
