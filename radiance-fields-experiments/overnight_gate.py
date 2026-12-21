"""Evaluate the frozen process.md physical prompt gate using the retained 117 text teacher."""
import argparse
from importlib import import_module
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

import overnight_models as recipes
from latent_report import bounded_embeddings
from run_streamed_radiance_growth import scores
from radiance_cycle.object_series import ERROR_KEY

DATA = recipes.pipeline.training.DATA
ROOT = recipes.pipeline.training.ROOT
PUBLISHED = DATA.parent / 'model-viewer/published'
LIMIT = .13858 * 1.15


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, indent=2))
    pending.replace(path)


def teacher():
    training = recipes.pipeline.training
    record = read(DATA/'117/provenance.json')
    config = dict(read(training.PARENT/'provenance.json')['config'], width=record['config']['width'])
    module = training.DenseAttention((384,), (64,64,3), training.Config.from_dict(config))
    manifest = read(PUBLISHED/'latent-117.json')
    binary = PUBLISHED / (manifest['checkpoint_sha256'] + '.bin')
    prefix = 'stages.text_to_image.'
    weights = {}
    for key, item in manifest['tensors'].items():
        if key.startswith(prefix):
            array = np.memmap(binary, mode='r', dtype='<f2' if item['dtype']=='float16' else '<f4',
                              offset=item['offset'], shape=tuple(item['shape']))
            weights[key.removeprefix(prefix)] = torch.from_numpy(np.array(array, dtype=np.float32))
    module.load_state_dict(weights)
    return module.cuda().eval().requires_grad_(False)


class PromptPipeline(nn.Module):
    field_key = 'image_to_field'
    config = SimpleNamespace(image_side=64)

    def __init__(self, model, text_model):
        super().__init__()
        self.model = model
        self.text_model = text_model

    def run(self, text, *, end):
        return self.model.decode(self.model.image_code(self.text_model(text)))


@torch.inference_mode()
def main(number):
    out = DATA/str(number)
    record = read(out/'provenance.json')
    if number == 125:
        model = recipes.base.build_model(record['latent_dim'])
    else:
        cfg = record['architecture']
        model = recipes.build_model(record['latent_dim'], volume=cfg['volume'], grid16=cfg['grid16'])
    checkpoint = out/record['checkpoint']
    assert recipes.pipeline.training.digest(checkpoint)==record['checkpoint_sha256']
    model.load_state_dict(torch.load(checkpoint,weights_only=True,mmap=True,map_location='cpu')['state'])
    model = PromptPipeline(model.cuda().eval(), teacher())
    corpus, text, dataset, prompt_set = recipes.pipeline.scenes.data.expanded_corpus()
    assert recipes.pipeline.training.digest(dataset)==record['dataset_sha256']
    prompts = read(DATA/prompt_set)
    assert prompts['objects']==[spec['name'] for spec in corpus.specs]
    # Use the existing cached canonical and three held-out prompt variants.
    held = bounded_embeddings(prompts['held_out'], ROOT)
    groups = [('canonical', text)] + [(f'held_out_{i+1}', value) for i,value in enumerate(held)]
    result = {}
    for name, vectors in groups:
        measured = scores(model, corpus, vectors)
        average = mean(row[ERROR_KEY] for row in measured.values())
        result[name] = dict(mean_rmse=average, mean_limit=LIMIT, passed=average<=LIMIT,
                            objects={key: {'rmse': row[ERROR_KEY]} for key,row in measured.items()})
        print(number,name,average,'pass',average<=LIMIT,flush=True)
        write(out/'quality-gate.partial.json',dict(prompts=result,passed=None))
    passed = all(row['passed'] for row in result.values())
    write(out/'quality-gate.json',dict(passed=passed,prompts=result,
          teacher_experiment=117, teacher_precision='published weights', criterion='process.md physical foreground RMSE'))
    (out/'quality-gate.partial.json').unlink(missing_ok=True)
    # 125 is the user's explicitly accepted viewer baseline.
    if number != 125:
        record['quality_accepted'] = passed
        record['quality_criterion']='process.md physical foreground RMSE'
    record['prompt_set']=prompt_set
    write(out/'provenance.json',record)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number',type=int)
    main(parser.parse_args().number)
