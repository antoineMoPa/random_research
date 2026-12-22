"""Check held-out voxel geometry using the exact mixed-precision viewer weights."""
import argparse
from importlib import import_module
import json

import numpy as np
import torch

from opacity_calibration import DATA, THRESHOLDS, evaluate, held_out_examples, summarize


def main(number):
    torch.set_num_threads(2)
    folder = DATA / str(number)
    record = json.loads((folder / 'provenance.json').read_text())
    calibration = json.loads((folder / 'opacity-calibration.json').read_text())
    published = DATA.parent / 'model-viewer/published'
    manifest = json.loads((published / f'latent-{number}.json').read_text())
    assert manifest['checkpoint_sha256'] == record['checkpoint_sha256'] == calibration['checkpoint_sha256']
    binary = published / (manifest['checkpoint_sha256'] + '.bin')
    assert binary.stat().st_size == manifest['weight_bytes']
    if isinstance(number, str):
        from daytime_image_teacher import build_model
        model = build_model(record['latent_dim'], variant=record['architecture']['variant'])
    else:
        model = import_module(f'{number:06}').build_model(record['latent_dim'])
    state = {}
    for name, tensor in manifest['tensors'].items():
        dtype = '<f2' if tensor['dtype'] == 'float16' else '<f4'
        stored = np.memmap(binary, mode='r', dtype=dtype, offset=tensor['offset'], shape=tuple(tensor['shape']))
        state[name] = torch.from_numpy(np.array(stored, dtype=np.float32))
    model.load_state_dict(state, assign=True)
    model.eval()
    rows = evaluate(model, held_out_examples())
    reference = calibration['held_out']
    assert [(row['group'], row['name']) for row in rows] == [(row['group'], row['name']) for row in reference]
    threshold = THRESHOLDS.index(0.5)
    results = {}
    for route in ('Field', 'Image'):
        original = summarize(reference, route, threshold)
        actual = summarize(rows, route, threshold)
        worst = max(abs(row[route]['iou'][threshold] - prior[route]['iou'][threshold])
                    for row, prior in zip(rows, reference, strict=True))
        results[route] = dict(original=original, viewer=actual,
                              delta={key: actual[key] - original[key] for key in original}, max_scene_iou_delta=worst)
    output = dict(experiment=number, checkpoint_sha256=manifest['checkpoint_sha256'], threshold=0.5,
                  results=results, viewer_scores=rows)
    (folder / 'viewer-precision-audit.json').write_text(json.dumps(output, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('numbers', type=int, nargs='+')
    for number in parser.parse_args().numbers:
        main(number)
