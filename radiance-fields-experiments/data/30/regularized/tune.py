"""Tune prompt augmentation on Experiment 30 without changing its object set."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

ARTIFACTS = Path(__file__).resolve().parent
SUPPORT = ARTIFACTS.parents[1]
ROOT = SUPPORT.parents[1]
sys.path.insert(0, str(SUPPORT))

from radiance_cycle.core import Config, Cycle
from radiance_cycle.data import embed_prompt_variations, expanded_prompt_variations, prompt_variations
from radiance_cycle.experiment import CheckpointPolicy, continue_joint, noise_diagnostics
from radiance_cycle.object_series import physical_quality_gate
from radiance_cycle.reporting import write_json


def evaluate(config, checkpoint, data, inputs, baseline):
    model = Cycle(config)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(saved['state'])
    model.eval()
    results = {}
    for name, embeddings in inputs.items():
        noise = noise_diagnostics(model, dict(data, text=embeddings))
        gate = physical_quality_gate(baseline['noise'], noise, baseline['anchors'])
        results[name] = gate
        print(name, 'PASS' if gate['passed'] else 'FAIL', f"{gate['mean_rmse']:.6f}",
              gate['failed_objects'], flush=True)
    return results


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--expanded', action='store_true',
                        help='Try a broader set of training transformations after the initial sweep.')
    args = parser.parse_args()
    torch.set_num_threads(4)
    base = ARTIFACTS.parent
    source = json.loads((base / 'provenance.json').read_text())
    checkpoint = base / source['checkpoint']
    dataset = base / 'runs/width164/dataset.pt'
    assert digest(dataset) == source['dataset_sha256']
    assert digest(checkpoint) == source['checkpoint_sha256']
    baseline = json.loads((SUPPORT / 'object-sweep-5/30/baseline.json').read_text())
    original = json.loads((base / 'quality-gate.json').read_text())
    for name, row in original['objects'].items():
        baseline['anchors'].setdefault(name, row['rmse'])

    config = Config(**source['config'])
    data = torch.load(dataset, weights_only=True)
    specs = data['specs']
    wording = prompt_variations(specs)
    paraphrases = json.loads((ARTIFACTS / 'paraphrases.json').read_text())
    training = [paraphrases[spec['name']][0] for spec in specs]
    held_out = [paraphrases[spec['name']][1] for spec in specs]
    assert all(a.casefold() != b.casefold() for a, b in zip(training, held_out))
    evaluation = {
        'canonical': data['text'],
        **dict(zip(('held_out_prefix', 'held_out_instruction', 'held_out_paraphrase'),
                   embed_prompt_variations([*wording['held_out'], held_out], ROOT))),
    }
    training_prompts = [*wording['training'], training]
    if args.expanded:
        training_prompts = expanded_prompt_variations(specs, paraphrases)['training']
    training_embeddings = embed_prompt_variations(training_prompts, ROOT)
    result_path = ARTIFACTS / 'tuning-results.json'
    if args.expanded:
        results = json.loads(result_path.read_text())
        assert results['deadline_epoch'] == args.deadline
        assert results['source_checkpoint_sha256'] == source['checkpoint_sha256']
        assert results['source_dataset_sha256'] == source['dataset_sha256']
        if 'selected' in results:
            return
    else:
        results = dict(experiment=30, config=asdict(config), deadline_epoch=args.deadline,
                       source_checkpoint_sha256=source['checkpoint_sha256'],
                       source_dataset_sha256=source['dataset_sha256'], trials={})

    def save_trial(label, path, dropout=None, steps=0, training_groups=0):
        print(label, flush=True)
        gates = evaluate(config, path, data, evaluation, baseline)
        entry = dict(checkpoint=str(path.relative_to(base)), sha256=digest(path), dropout=dropout,
                     continuation_steps=steps, training_groups=training_groups, gates=gates,
                     accepted=all(g['passed'] for g in gates.values()))
        results['trials'][label] = entry
        write_json(result_path, results)
        return entry

    if not args.expanded:
        save_trial('original', checkpoint)
        template_run = ARTIFACTS / 'runs/post_joint-03500/training.pt'
        if template_run.exists():
            save_trial('templates-dropout-02', template_run, 0.02, 3500, 3)

    recipes = (
            ('paraphrases-dropout-01', 0.01, 3500, 2),
            ('paraphrases-dropout-02', 0.02, 4500, 3),
            ('paraphrases-dropout-005', 0.005, 5000, 4),
            ('paraphrases-dropout-04', 0.04, 4500, 3))
    if args.expanded:
        recipes = (
            ('expanded-dropout-01', 0.01, 5500, 2),
            ('expanded-dropout-02', 0.02, 6000, 2),
            ('expanded-dropout-005', 0.005, 7000, 2),
        )
    for label, dropout, steps, paraphrase_weight in recipes:
        if time.time() + 600 >= args.deadline:
            break
        run = ARTIFACTS / 'runs' / label
        candidate = run / f'post_joint-{steps:05d}' / 'training.pt'
        if not candidate.exists():
            torch.manual_seed(731566)
            variants = torch.cat((training_embeddings,
                                  training_embeddings[3:4].repeat(paraphrase_weight - 1, 1, 1)))
            continue_joint(dict(data, text_variants=variants), config, checkpoint.parent, run,
                           steps=steps, report_every=250, device='cuda', deadline=args.deadline - 60,
                           checkpoint_policy=CheckpointPolicy.PHASE_ENDS, text_dropout=dropout)
        trial = save_trial(label, candidate, dropout, steps, len(training_embeddings))
        trial['paraphrase_weight'] = paraphrase_weight
        if trial['accepted']:
            results['selected'] = label
            break

    results['finished_epoch'] = time.time()
    write_json(result_path, results)


if __name__ == '__main__':
    main()
