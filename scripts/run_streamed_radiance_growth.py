"""Run the original radiance cycle at four exact subject counts, after image-to-field."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from functools import partial
import json
import math
from multiprocessing import get_context
from pathlib import Path
import sqlite3
from statistics import mean
import subprocess
import time

import torch

from run_radiance_angle_sweep import DATA, ROOT, artifact, prepare_notebook, read, run, save_report
from radiance_cycle.color_experiments import (PARAPHRASES, composed_embeddings, composed_trim_embeddings,
                                              hash_file, prompt_groups)
from radiance_cycle.core import BACKGROUND, Config, Cycle, render_field
from radiance_cycle.data import embed
from radiance_cycle.experiment import CheckpointPolicy, continue_joint
from radiance_cycle.final_preview import standard_report_format
from radiance_cycle.object_series import ERROR_KEY, physical_quality_gate
from radiance_cycle.pose_evaluation import NOVEL
from radiance_cycle.reporting import save_prompt_set, write_json
from radiance_cycle.source_degradation import RECIPE as SOURCE_RECIPE
from radiance_cycle.streamed_data import CycleRows, build_row, catalog_growth, unique_objects

PLAN = ((96, 256), (97, 512), (98, 2001), (99, 4096))
ANCHOR = 95
BATCH_SIZE = 8
EPOCHS = 12
ROW_FOLDER = ROOT / 'data/radiance-field-streamed/rows'


class PreviewRows:
    def __init__(self, corpus, key):
        self.corpus = corpus
        self.key = key

    def __len__(self):
        return len(self.corpus)

    def __getitem__(self, selection):
        if isinstance(selection, slice):
            selection = range(*selection.indices(len(self)))
        return self.corpus.batch(selection, (self.key,))[self.key]


def bounded_embeddings(groups, root):
    unique = dict.fromkeys(phrase for group in groups for phrase in group)
    phrases = list(unique)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ref = root / '.venv/model-cache/models--sentence-transformers--all-MiniLM-L6-v2/refs/main'
    if ref.is_file():
        revision = f'{ref.read_text().strip()}:{device}'
        vectors = cached_embeddings(phrases, root, revision, device=device)
    else:
        vectors = torch.cat([embed([{'description': text} for text in phrases[start:start + 48]], root, device=device)
                             for start in range(0, len(phrases), 48)])
    ids = {text: index for index, text in enumerate(phrases)}
    return vectors[torch.tensor([[ids[text] for text in group] for group in groups])]


def cached_embeddings(phrases, root, revision, *, device='cpu'):
    cache_dir = root / 'data/radiance-field-streamed'
    cache_dir.mkdir(parents=True, exist_ok=True)
    vectors = torch.empty((len(phrases), 384), dtype=torch.float32)
    with closing(sqlite3.connect(cache_dir / 'prompt-embeddings.sqlite', timeout=30)) as cache:
        cache.execute('CREATE TABLE IF NOT EXISTS embeddings (revision TEXT, prompt TEXT, vector BLOB, '
                      'PRIMARY KEY (revision, prompt)) WITHOUT ROWID')
        for start in range(0, len(phrases), 48):
            batch = phrases[start:start + 48]
            parameters = ','.join('?' for _ in batch)
            known = dict(cache.execute(
                f'SELECT prompt, vector FROM embeddings WHERE revision = ? AND prompt IN ({parameters})',
                (revision, *batch)))
            missing = [text for text in batch if text not in known]
            if missing:
                computed = embed([{'description': text} for text in missing], root, device=device)
                added = {text: value.float().contiguous().numpy().tobytes()
                         for text, value in zip(missing, computed, strict=True)}
                cache.executemany('INSERT OR IGNORE INTO embeddings VALUES (?, ?, ?)',
                                  [(revision, text, value) for text, value in added.items()])
                cache.commit()
                known.update(added)
            vectors[start:start + len(batch)] = torch.stack([
                torch.frombuffer(bytearray(known[prompt]), dtype=torch.float32) for prompt in batch
            ])
    return vectors


def training_prompts(specs, text, previous, color_variants):
    prompt_data = dict(specs=specs, text=text, color_variants=color_variants)
    paraphrases = read(DATA / '30/regularized/paraphrases.json') | PARAPHRASES
    prompts, variants, groups = prompt_groups(
        ROOT, prompt_data, paraphrases, compact_version=3, short_prompts=True,
        encode_groups=bounded_embeddings, inherited_prompts=previous)
    prompts['objects'] = [spec['name'] for spec in specs]
    for name, (embedding, transferred) in (
        ('cross_object_color_augmentation', composed_embeddings(ROOT, prompt_data, prompt_data)),
        ('anchored_color_augmentation', composed_embeddings(ROOT, prompt_data, prompt_data, use_trained_anchor=True)),
        ('trim_color_augmentation', composed_trim_embeddings(prompt_data, prompt_data)),
    ):
        prompts[name] = transferred
        if transferred:
            variants = torch.cat((variants, embedding[None]))
    return prompts, variants, groups


@torch.inference_mode()
def scores(model, corpus, text):
    model.eval()
    device = next(model.parameters()).device
    result = {}
    for start in range(0, len(corpus), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(corpus))
        specs = corpus.specs[start:end]
        target = corpus.batch(range(start, end), ('heldout',))['heldout'].to(device)
        field = model.run(text[start:end].to(device), end=model.field_key)
        prediction = torch.stack([render_field(field, yaw, pitch, model.config.image_side)
                                  for yaw, pitch in NOVEL], dim=1)
        # Foreground RMSE is defined for every nonempty mask, including isolated pixels.
        foreground = (target - target.new_tensor(BACKGROUND)).abs().amax(-1) > 1e-5
        pixels = foreground.sum(dim=(1, 2, 3))
        if (pixels == 0).any():
            missing = [spec['name'] for spec, count in zip(specs, pixels.tolist(), strict=True) if count == 0]
            raise ValueError(f'No foreground pixels in the novel reference views for {missing}')
        squared = (prediction - target).square().masked_fill_(~foreground[..., None], 0)
        rmses = (squared.sum(dim=(1, 2, 3, 4)) / (3 * pixels)).sqrt().tolist()
        result.update((spec['name'], {ERROR_KEY: rmse}) for spec, rmse in zip(specs, rmses, strict=True))
    return result


def score_and_gate(model, corpus, groups, out, parent):
    reference = read(DATA / 'object-sweep-5/30/baseline.json')
    previous = read(artifact(parent, 'quality-gate.json'))['prompts']
    anchors = dict(reference['anchors'])
    anchors.update({name: value['rmse'] for name, value in read(artifact(30, 'quality-gate.json'))['objects'].items()
                    if name not in anchors})
    anchors.update({name: value['rmse'] for name, value in previous['canonical']['objects'].items()
                    if name not in anchors})
    gates, relative = {}, {}
    for name, text in groups:
        measured = scores(model, corpus, text)
        gates[name] = physical_quality_gate(reference['noise'], measured, anchors, require_per_object=False)
        matching = {obj: {ERROR_KEY: row['rmse']} for obj, row in previous[name]['objects'].items()}
        relative[name] = physical_quality_gate(matching, {obj: measured[obj] for obj in matching},
                                              require_per_object=False)
    accepted = all(gate['passed'] for gate in gates.values())
    write_json(out / 'quality-gate.json', dict(passed=accepted, prompts=gates))
    write_json(out / 'relative-quality-gate.json', dict(parent=parent,
        passed=all(gate['passed'] for gate in relative.values()), prompts=relative,
        mean_rmse_delta={label: gate['mean_rmse'] - gate['baseline_mean_rmse'] for label, gate in relative.items()}))
    return accepted


def anchor_experiment():
    out = DATA / str(ANCHOR)
    run_dir = out / 'runs/width164'
    dataset = run_dir / 'dataset.pt'
    base = torch.load(dataset, mmap=True, map_location='cpu', weights_only=True)
    provenance = out / 'provenance.json'
    if not provenance.is_file():
        source = read(run_dir / 'source.json')
        checkpoint = run_dir / f"post_joint-{source['additional_steps']:05}" / 'training.pt'
        state = torch.load(checkpoint, mmap=True, weights_only=True, map_location='cpu')
        accepted = read(out / 'quality-gate.json')
        target_dims = ('text_dim', 'image_side', 'field_side')
        if (not accepted['passed'] or state['step'] != source['additional_steps']
                or any(state['config'][key] != base['config'][key] for key in target_dims)):
            raise ValueError('Experiment 95 does not have matching completed training and a passing gate')
        parent = read(artifact(94, 'provenance.json'))
        if Path(source['checkpoint']).resolve() != (DATA / '94' / parent['checkpoint']).parent.resolve():
            raise ValueError('Experiment 95 does not extend the verified Experiment 94 checkpoint')
        torch.testing.assert_close(base['text'][:parent['object_count']], torch.load(
            DATA / '94/runs/width164/dataset.pt', mmap=True, weights_only=True)['text'])
        write_json(provenance, dict(experiment=ANCHOR, parent_experiment=94, config=state['config'],
            quality_accepted=True, quality_criterion='mean', training_batch_size=source['batch_size'],
            checkpoint=str(checkpoint.relative_to(out)), checkpoint_sha256=hash_file(checkpoint),
            dataset_sha256=hash_file(dataset), object_count=len(base['specs']),
            continuation_steps=state['step'], learning_rate=source['learning_rates'][0],
            extra_objects=base['extra_objects'], parameters=sum(value.numel() for value in state['state'].values())))
    record = read(provenance)
    if 'prompt_set' not in record:
        record['prompt_set'] = read(out / 'short-prompt-scores.json')['prompt_set']
        prompts = read(DATA / record['prompt_set'])
        if prompts['objects'] != [spec['name'] for spec in base['specs']]:
            raise ValueError('Experiment 95 prompt snapshot differs from its retained objects')
        write_json(provenance, record)
    return base, record


def fit_one(number, target, base, config, candidates, previous, previous_record, *, steps=None, decoder_only=False):
    out = DATA / str(number)
    run_dir = out / 'runs' / f'width{config.width}'
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset = run_dir / 'dataset.pt'
    prior_index = DATA / str(previous) / 'runs' / f'width{config.width}' / 'dataset.pt'
    prior = torch.load(prior_index, mmap=True, map_location='cpu', weights_only=True)
    prior_additions = prior['specs'][len(base['specs']):]
    new_additions = catalog_growth(prior['specs'], candidates, target)
    additions = prior_additions + new_additions
    paths = [build_row(ROOT, base['config'], ROW_FOLDER, spec) for spec in additions]
    corpus = CycleRows(base, additions, paths)
    phrases = [spec['description'] for spec in new_additions]
    text = torch.cat((prior['text'], bounded_embeddings([phrases], ROOT)[0])) if phrases else prior['text']
    prompts, variants, groups = training_prompts(corpus.specs, text, read(DATA / previous_record['prompt_set']),
                                                 base['color_variants'])
    run_index = dict(specs=corpus.specs, extra_objects=base['extra_objects'], text=groups[0][1],
                     yaw_degrees=base['yaw_degrees'])
    prompt_set = save_prompt_set(DATA, prompts)
    if not dataset.is_file():
        pending = dataset.with_suffix('.pending')
        torch.save(run_index, pending)
        pending.replace(dataset)
    elif torch.load(dataset, mmap=True, weights_only=True)['specs'] != corpus.specs:
        raise ValueError(f'Experiment {number} has a different saved corpus')
    if not (ROOT / 'radiance-fields-experiments' / f'{number:06d}.ipynb').exists():
        change = (f'Train only the new {config.decoder_attention_width}-wide 3D decoder cross-attention '
                  f'for {steps:,} updates. ' if decoder_only else f'Train for {EPOCHS} full passes. ')
        prepare_notebook(number, f'# Experiment {number} · {target:,} training objects\n\n'
            f'Continue the full radiance cycle from Experiment {previous}. Retain the inherited objects and '
            f'color variants for {len(corpus):,} total training entries. {change}'
            'Use patterned backgrounds, source degradation, multiview corruption, and random-camera silhouette loss.', target)
    steps = steps if steps is not None else EPOCHS * math.ceil(len(corpus) / BATCH_SIZE)
    checkpoint = run_dir / f'post_joint-{steps:05}' / 'training.pt'
    parent_checkpoint = DATA / str(previous) / previous_record['checkpoint']
    if not checkpoint.is_file():
        model, _ = continue_joint(corpus.training_data(groups[0][1], variants), config, parent_checkpoint.parent,
            run_dir, steps=steps, report_every=100, device='cuda', checkpoint_policy=CheckpointPolicy.TRAINING_ONLY,
            learning_rate=.0003, text_dropout=.01, resume=True, batch_size=BATCH_SIZE, decoder_only=decoder_only)
    else:
        model = Cycle(config).to('cuda')
        model.load_state_dict(torch.load(checkpoint, mmap=True, map_location='cpu', weights_only=True)['state'])
    (run_dir / 'time-limit.pt').unlink(missing_ok=True)
    if (out / 'provenance.json').is_file():
        return model, corpus, run_index, read(out / 'provenance.json')
    accepted = score_and_gate(model, corpus, groups, out, previous)
    short = {}
    for name, embeddings in zip(prompts['short_held_out'], bounded_embeddings(list(prompts['short_held_out'].values()), ROOT)):
        rows = {obj: metrics[ERROR_KEY] for obj, metrics in scores(model, corpus, embeddings).items()}
        short[name] = dict(objects=rows, mean_rmse=sum(rows.values()) / len(rows))
    write_json(out / 'short-prompt-scores.json', dict(prompt_set=prompt_set, scores={str(number): short}))
    record = dict(experiment=number, parent_experiment=previous, continuation_steps=steps,
        checkpoint=str(checkpoint.relative_to(out)), checkpoint_sha256=hash_file(checkpoint),
        dataset_sha256=hash_file(dataset), source_checkpoint_sha256=hash_file(parent_checkpoint),
        source_degradation=SOURCE_RECIPE, extra_objects=base['extra_objects'],
        added_mesh_ids=[spec['id'] for spec in additions], quality_accepted=accepted,
        quality_criterion='mean', object_count=target, training_entry_count=len(corpus),
        parameters=sum(parameter.numel() for parameter in model.parameters()), prompt_set=prompt_set,
        training_batch_size=BATCH_SIZE, learning_rate=.0003, config=asdict(config))
    if decoder_only:
        record['trainable_parameters'] = sum(parameter.numel() for name, parameter in model.named_parameters()
                                             if name.startswith('stages.multiview_to_field.decoder_attention.'))
    write_json(out / 'provenance.json', record)
    return model, corpus, run_index, record


def prune_completed_checkpoints(plan=PLAN):
    accepted = {}
    for path in DATA.glob('*/provenance.json'):
        if not path.parent.name.isdecimal() or int(path.parent.name) < 43:
            continue
        record = read(path)
        checkpoint = path.parent / record.get('checkpoint', 'missing')
        if not (record.get('quality_accepted') and checkpoint.is_file()):
            continue
        gate = read(path.with_name('quality-gate.json'))['prompts']
        accepted[int(path.parent.name)] = checkpoint, gate
    shared = set.intersection(*(set(gate['canonical']['objects']) for _, gate in accepted.values()))
    if not shared:
        raise ValueError('Cannot compare retained cycle checkpoints without shared objects')
    best = min(accepted, key=lambda number: mean(
        group['objects'][name]['rmse'] for group in accepted[number][1].values() for name in shared))
    keep = {accepted[best][0], accepted[max(accepted)][0]}
    for number, _ in plan:
        out = DATA / str(number)
        checkpoint = out / read(out / 'provenance.json')['checkpoint']
        for path in (checkpoint, checkpoint.parent.parent / 'time-limit.pt'):
            if path in keep or not path.is_file():
                continue
            if (path.is_symlink() or not path.resolve().is_relative_to(out.resolve())
                    or not (out / 'index.html').is_file()
                    or subprocess.run(['git', 'check-ignore', '-q', '--', str(path)], cwd=ROOT).returncode):
                raise ValueError(f'Cannot prune {path}')
            path.unlink()
    print(f'Retained accepted cycle checkpoints for {sorted({best, max(accepted)})}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-for-image-field', action='store_true')
    parser.add_argument('--prepare-only', type=int, choices=tuple(count for _, count in PLAN),
                        help='Cache mesh teachers for this subject count without training')
    parser.add_argument('--prepare-workers', type=int, choices=(1, 2), default=1)
    parser.add_argument('--prepare-prompts', action='store_true',
                        help='Warm the prompt embedding cache for the original-cycle runs')
    parser.add_argument('--decoder-attention', action='store_true',
                        help='Run Experiment 100 from the latest accepted original-cycle parent')
    args = parser.parse_args()
    ROW_FOLDER.mkdir(parents=True, exist_ok=True)
    if args.prepare_prompts:
        base, anchor = anchor_experiment()
        index = torch.load(ROOT / 'data/image-field-native/dataset-4096.pt', mmap=True, weights_only=True)
        specs, text, prompts = base['specs'], base['text'], read(DATA / anchor['prompt_set'])
        for _, count in PLAN:
            additions = catalog_growth(specs, index['mesh_specs'], count)
            text = torch.cat((text, bounded_embeddings([[spec['description'] for spec in additions]], ROOT)[0]))
            specs = specs + additions
            prompts, _, _ = training_prompts(specs, text, prompts, base['color_variants'])
            bounded_embeddings(list(prompts['short_held_out'].values()), ROOT)
            print(f'Cached prompt embeddings for {count} training subjects', flush=True)
        return
    if args.prepare_only:
        base = torch.load(DATA / str(ANCHOR) / 'runs/width164/dataset.pt', mmap=True, weights_only=True)
        index_path = (ROOT / 'data/image-field-native/dataset-4096.pt' if args.prepare_only == 4096
                      else ROOT / 'data/image-field-catalog/dataset.pt')
        index = torch.load(index_path, mmap=True, weights_only=True)
        additions = catalog_growth(base['specs'], index['mesh_specs'], args.prepare_only)
        prepare = partial(build_row, ROOT, base['config'], ROW_FOLDER)
        with ProcessPoolExecutor(args.prepare_workers, mp_context=get_context('spawn')) as workers:
            for i, _ in enumerate(workers.map(prepare, additions), 1):
                if i % 50 == 0 or i == len(additions):
                    print(f'Prepared {i}/{len(additions)} additional mesh teachers', flush=True)
        return
    if args.wait_for_image_field:
        prerequisite = ROOT / 'image-radiance-fields-experiments/000236.ipynb'
        while not prerequisite.is_file():
            time.sleep(30)
    if not torch.cuda.is_available():
        parser.error('The full radiance cycle requires host CUDA')
    corpus_index = ROOT / 'data/image-field-native/dataset-4096.pt'
    candidates = torch.load(corpus_index, mmap=True, map_location='cpu', weights_only=True)['mesh_specs']
    base, previous_record = anchor_experiment()
    config = Config.from_dict(previous_record['config'])
    previous = ANCHOR
    plan = PLAN
    if args.decoder_attention:
        config = replace(config, decoder_attention_width=16)
        plan = ((100, len(unique_objects(base['specs']))),)
    for number, target in plan:
        out = DATA / str(number)
        notebook = ROOT / 'radiance-fields-experiments' / f'{number:06d}.ipynb'
        complete = notebook.is_file() and json.loads(notebook.read_text())['metadata']['radiance_experiment']['status'] == 'complete'
        if complete and (out / 'index.html').is_file():
            previous_record = read(out / 'provenance.json')
        else:
            model, corpus, index, previous_record = fit_one(number, target, base, config, candidates, previous,
                previous_record, steps=1200 if args.decoder_attention else None, decoder_only=args.decoder_attention)
            if not (out / 'pipeline-preview.html').is_file():
                standard_report_format(model, dict(index, image=PreviewRows(corpus, 'image'),
                                                    multiview=PreviewRows(corpus, 'multiview')),
                                       out / 'pipeline-preview.html')
            del model, corpus
            torch.cuda.empty_cache()
            for option, stem in (('--varied-angles', 'varied-angles'), ('--degraded-source', 'degraded-source')):
                if not (out / f'{stem}-image-to-3d-scores.json').is_file():
                    run('-m', 'radiance_cycle.pose_evaluation', str(number), '--device', 'cuda', option)
            from radiance_cycle.final_preview import update_unseen_field_report
            update_unseen_field_report(out / 'pipeline-preview.html')
            save_report(number, target)
            if previous_record['quality_accepted'] and not args.decoder_attention:
                run('radiance-fields-experiments/model-viewer/export.py')
        previous = number
    prune_completed_checkpoints(plan)


if __name__ == '__main__':
    main()
