"""Select a learning rate and continuation length for a widened radiance model."""
import os
import shutil
import time
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch

from .color_experiments import read_json, run_experiment
from .core import Config, Cycle
from .final_preview import standard_report_format
from .reporting import save_prompt_set, write_json


def _physical_scores(directory):
    gates = read_json(directory / 'quality-gate.json')
    prompts = {name: group['mean_rmse'] for name, group in gates['prompts'].items()}
    return dict(passed=gates['passed'], prompts=prompts,
                held_out_mean=mean(value for name, value in prompts.items() if name != 'canonical'))


def tune_growth(root, number, parent, *, short_steps=500, long_steps=1500):
    """Screen three rates, compare training lengths, and check a leading edge rate."""
    if not 0 < short_steps < long_steps:
        raise ValueError('Expected two increasing continuation lengths')
    root = Path(root)
    base = root / 'radiance-fields-experiments/data'
    out, source = base / str(number), base / str(parent)
    if number <= parent or not read_json(source / 'provenance.json')['config'].get('field_width'):
        raise ValueError('Tuning requires a newer experiment number and a widened parent')
    reference = _physical_scores(source)
    if not reference['passed']:
        raise ValueError('Tuning requires an accepted parent')
    launch_deadline = float(os.environ.get('RADIANCE_LAUNCH_DEADLINE', 'inf'))
    trials = {}

    def run(rate, steps):
        label = f'lr-{rate:g}-steps-{steps}'
        directory = out / 'runs' / 'tuning' / label
        provenance = directory / 'provenance.json'
        if not provenance.is_file():
            if time.time() >= launch_deadline:
                return
            print(f'Experiment {number} tuning: {steps:,} steps at learning rate {rate:g}', flush=True)
            try:
                run_experiment(root, number, parent=parent, preserve_dataset=True,
                               steps=steps, learning_rate=rate, trial=label)
            except TimeoutError:
                if time.time() >= launch_deadline:
                    return
                raise
        record = read_json(provenance)
        if record['learning_rate'] != rate or record['continuation_steps'] != steps:
            raise ValueError(f'Trial recipe mismatch in {provenance}')
        color = read_json(directory / 'color-composition.json')
        votes = {}
        for name, groups in color.items():
            hits = [row['prefers_requested'] for group in groups.values() for row in group.values()]
            votes[name] = dict(matches=sum(hits), total=len(hits))
        trials[label] = dict(learning_rate=rate, steps=steps, **_physical_scores(directory),
                             color=votes)
        source_log = directory / Path(record['checkpoint']).parent.parent / 'source.json'
        launch = read_json(source_log)
        trials[label].update({key: launch[key] for key in ('device', 'started_at_epoch') if key in launch})
        write_json(out / 'tuning-results.json', dict(parent=parent, reference=reference,
                                                   trials=trials, selected=None))

    for rate in (0.0001, 0.00003, 0.0002):
        run(rate, short_steps)
    ranked = sorted((trial for trial in trials.values() if trial['passed']),
                    key=lambda trial: trial['held_out_mean'])
    for candidate in ranked[:2]:
        run(candidate['learning_rate'], long_steps)

    passing = [trial for trial in trials.values() if trial['passed']]
    if passing:
        candidate = min(passing, key=lambda trial: trial['held_out_mean'])
        steps = long_steps * 2 if candidate['steps'] == long_steps else max(1, short_steps // 2)
        if steps not in (short_steps, long_steps):
            run(candidate['learning_rate'], steps)

    passing = [trial for trial in trials.values() if trial['passed']]
    if passing:
        candidate = min(passing, key=lambda trial: trial['held_out_mean'])
        edge_rate = {0.00003: 0.000015, 0.0002: 0.0003}.get(candidate['learning_rate'])
        if edge_rate is not None:
            run(edge_rate, candidate['steps'])

    if not trials:
        raise TimeoutError('No tuning trials completed before the experiment launch window closed')
    best = min(trials, key=lambda label: (not trials[label]['passed'], trials[label]['held_out_mean']))
    selected = (best if trials[best]['passed'] and trials[best]['held_out_mean'] < reference['held_out_mean']
                else None)
    result = dict(parent=parent, reference=reference, trials=trials, best_trial=best, selected=selected)

    winner = out / 'runs' / 'tuning' / best
    record = read_json(winner / 'provenance.json')
    checkpoint = winner / record['checkpoint']
    config = Config.from_dict(record['config'])
    model = Cycle(config)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu')['state'])
    relative_dataset = Path('runs') / f'width{config.width}' / 'dataset.pt'
    dataset_path = out / relative_dataset
    dataset_path.parent.mkdir(exist_ok=True)
    if not dataset_path.exists():
        os.link(winner / relative_dataset, dataset_path)
    data = torch.load(dataset_path, weights_only=True, map_location='cpu')
    standard_report_format(model, data, out / 'pipeline-preview.html',
                           title=f'Experiment {number} · Full radiance pipeline')
    if 'prompt_set' not in record:
        record['prompt_set'] = save_prompt_set(base, read_json(winner / 'prompts.json'))
    for filename in ('quality-gate.json', 'relative-quality-gate.json',
                     'color-composition.json', 'color-preview.webp'):
        shutil.copyfile(winner / filename, out / filename)
    record['checkpoint'] = str(checkpoint.relative_to(out))
    record['best_trial'] = best
    record['quality_accepted'] = selected is not None
    write_json(out / 'tuning-results.json', result)
    with TemporaryDirectory(dir=out) as temporary:
        staged = Path(temporary) / 'provenance.json'
        write_json(staged, record)
        staged.replace(out / staged.name)
    return result
