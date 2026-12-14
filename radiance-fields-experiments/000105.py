"""Double the training set of 104, keeping its widths, step counts and seed.

Run prepare_105.py first to stream licensed meshes or restore missing rows.
The shared model layers, losses and backpropagation live in 000101.py.
"""
from importlib import import_module
import json
import sys
import torch

training = import_module('000101')
DATA, ROOT = training.DATA, training.ROOT
OUT = DATA / '105'
INDEX = OUT / 'runs/latent/dataset.pt'
sys.path.insert(0, str(ROOT / 'scripts'))
from radiance_cycle.data import expanded_prompt_variations
from radiance_cycle.pose_evaluation import UNSEEN
from radiance_cycle.reporting import save_prompt_set
from radiance_cycle.streamed_data import CycleRows, unique_objects


def expanded_corpus():
    from run_streamed_radiance_growth import bounded_embeddings
    original, vectors = training.corpus99()
    parent = training.read(DATA / '104/provenance.json')
    assert training.digest(DATA / '99/runs/width164/dataset.pt') == parent['dataset_sha256']
    journal = OUT / 'sources.jsonl'
    additions = [json.loads(line) for line in journal.read_text().splitlines()]
    if len(additions) != 4096:
        raise ValueError(f'Run prepare_105.py to finish preparing meshes ({len(additions)}/4096)')
    specs = original.specs + additions
    folder = ROOT / 'pages/3d_games_and_rendering_research/neural-lod/jobines'
    excluded = {training.digest(folder / (name + '.glb')) for name in UNSEEN}
    excluded.update(s.get('source_sha256') for s in original.specs)
    hashes = {s['source_sha256'] for s in additions}
    assert len(hashes) == 4096 and not hashes.intersection(excluded)
    assert len(unique_objects(specs)) == 8192 and len({s['name'].casefold() for s in specs}) == 8234
    assert not {s['name'].casefold().replace(' ', '-') for s in additions}.intersection(UNSEEN)
    rows = [ROOT / 'data/radiance-field-streamed/rows' / (s['source_sha256'] + '.npz') for s in additions]
    if not all(path.is_file() for path in rows):
        raise FileNotFoundError('Restore the training cache with prepare_105.py')
    corpus = CycleRows(original.base, specs[original.inherited:], original.paths + rows)
    if not INDEX.exists():
        print('Encoding new TRELLIS captions')
        new = bounded_embeddings([[s['description'] for s in additions]], ROOT)[0]
        prior = training.read(DATA / parent['prompt_set'])
        held = expanded_prompt_variations(additions, {})['held_out']
        prompts = dict(objects=[s['name'] for s in specs],
                       held_out=[a + b for a, b in zip(prior['held_out'], held, strict=True)])
        INDEX.parent.mkdir(parents=True, exist_ok=True)
        pending = INDEX.with_suffix('.pending')
        torch.save(dict(specs=specs, text=torch.cat((vectors, new)),
                        prompt_set=save_prompt_set(DATA, prompts)), pending)
        pending.replace(INDEX)
    index = torch.load(INDEX, weights_only=True)
    assert index['specs'] == specs and torch.equal(index['text'][:len(original)], vectors)
    return corpus, index['text'], INDEX, index['prompt_set']


if __name__ == '__main__':
    training.main(number=105, widths=import_module('000103').WIDTHS, steps=7759,
                  text_steps=7750, image_steps=7750, dataset=expanded_corpus)
