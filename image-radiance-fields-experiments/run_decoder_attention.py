"""Run the paired decoder-attention trials on one GPU, with fixed training budgets."""
import json
import subprocess
import sys

from run_overfit_sequence import HERE, ROOT, RECIPE_KEYS


PARENT = HERE / 'data/000235'


def main():
    recipe = json.loads((PARENT / 'recipe.json').read_text())
    output = HERE / 'data/000239'
    if not ((HERE / '000239.ipynb').is_file() and (output / 'standard_report_format.html').is_file()):
        command = [
            sys.executable, '-u', str(HERE / 'experiment.py'), '--number', '239',
            '--count', str(len(recipe['training_objects'])), '--device', 'cuda', '--steps', '1200',
            '--parent', str((PARENT / 'checkpoint.pt').relative_to(ROOT)),
            '--source-dataset', recipe['source_dataset'], '--sequence-control', '--freeze-parent',
            '--decoder-attention-width', '16',
        ]
        for key in RECIPE_KEYS:
            if key != 'steps':
                command.extend((f'--{key.replace("_", "-")}', str(recipe[key])))
        if recipe['pool_field_target']:
            command.append('--pool-field-target')
        subprocess.run(command, cwd=ROOT, check=True)
    subprocess.run([sys.executable, '-u', 'scripts/run_streamed_radiance_growth.py', '--decoder-attention'],
                   cwd=ROOT, check=True)
    if not json.loads((output / 'recipe.json').read_text())['quality_accepted']:
        (output / 'checkpoint.pt').unlink(missing_ok=True)


if __name__ == '__main__':
    main()
