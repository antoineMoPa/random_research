"""Test whether frozen voxel autoencoder consistency improves image-derived codes.

Reencode the predicted voxel grid and interpolate its code with the original
image code. Select the interpolation on seen scenes before scoring held-out ones.
"""
import argparse
from importlib import import_module
import json
from statistics import mean

import torch

from opacity_calibration import DATA, THRESHOLDS, pipeline, held_out_examples, scores
import seen_comparison

MIXES = (0., .25, .5, .75, 1.)


@torch.inference_mode()
def evaluate(model, examples):
    rows = []
    for group, name, target, rgb in examples:
        target = target[None]
        if rgb is None:
            rgb = pipeline.render_field(target, *pipeline.ISO, side=64)[0]
        rgb = rgb[None]
        bg = rgb.new_tensor(pipeline.BACKGROUND)
        pixels = pipeline.quantize(rgb)
        source = torch.where((pixels == pipeline.quantize(bg)).all(-1, keepdim=True), bg, pixels.float()/255)
        image_code = model.image_code(source)
        initial = model.decode(image_code)
        consistent = model.encode(initial)
        variants = {}
        for mix in MIXES:
            prediction = initial if mix == 0 else model.decode(image_code.lerp(consistent, mix))
            variants[str(mix)] = scores(prediction[..., 3], target[..., 3])
        rows.append(dict(group=group, name=name, variants=variants))
        print(group, name, {mix: round(variants[str(mix)]['iou'][9], 4) for mix in MIXES}, flush=True)
    return rows


def summary(rows, mix, index):
    return {metric: mean(row['variants'][str(mix)][metric][index] for row in rows)
            for metric in ('iou', 'precision', 'recall')}


def main(number):
    torch.set_num_threads(4)
    folder = DATA / str(number)
    record = json.loads((folder / 'provenance.json').read_text())
    checkpoint = folder / record['checkpoint']
    assert pipeline.training.digest(checkpoint) == record['checkpoint_sha256']
    if isinstance(number, str):
        from daytime_image_teacher import build_model
        model = build_model(record['latent_dim'], variant=record['architecture']['variant'])
    else:
        model = import_module(f'{number:06}').build_model(record['latent_dim'])
    state = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')['state']
    model.load_state_dict(state, assign=True)
    model.eval()
    seen = evaluate(model, seen_comparison.examples())
    best = max(((mix, index) for mix in MIXES for index in range(len(THRESHOLDS))),
               key=lambda setting: summary(seen, *setting)['iou'])
    print('Selected on seen scenes:', best[0], THRESHOLDS[best[1]], flush=True)
    held_out = evaluate(model, held_out_examples())
    baseline = (0., THRESHOLDS.index(.5))
    selected = dict(mix=best[0], threshold=THRESHOLDS[best[1]],
                    seen_baseline=summary(seen, *baseline), seen_calibrated=summary(seen, *best),
                    held_out_baseline=summary(held_out, *baseline), held_out_calibrated=summary(held_out, *best))
    results = dict(experiment=number, checkpoint_sha256=record['checkpoint_sha256'],
                   thresholds=THRESHOLDS, mixes=MIXES, selected=selected, seen=seen, held_out=held_out)
    (folder / 'image-latent-consistency.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(selected, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number', type=int)
    main(parser.parse_args().number)
