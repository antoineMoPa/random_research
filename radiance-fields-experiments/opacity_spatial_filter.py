"""Compare local opacity filtering on 64³ surface reconstructions.

Select thresholds and filters only on seen scenes. The held-out evaluation
checks whether removing isolated or weak local opacity improves voxel geometry.
"""
import argparse
from importlib import import_module
import json
from statistics import mean

import torch
import torch.nn.functional as F

from opacity_calibration import DATA, THRESHOLDS, ROUTES, pipeline, held_out_examples, scores
import seen_comparison

RATIOS = (.5, .65, .8, .9)
SMOOTHING = (.25, .5)


def opacity_variants(opacity):
    value = opacity[:, None]
    local_max = F.max_pool3d(value, 3, stride=1, padding=1)[:, 0]
    averaged = F.avg_pool3d(value, 3, stride=1, padding=1, count_include_pad=False)[:, 0]
    variants = {'none': opacity}
    for ratio in RATIOS:
        variants[f'local-max-{ratio}'] = opacity * (opacity >= local_max * ratio)
    for weight in SMOOTHING:
        variants[f'smooth-{weight}'] = opacity.lerp(averaged, weight)
    return variants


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
        outputs = {'Field': model.decode(model.encode(target)), 'Image': model.decode(model.image_code(source))}
        row = dict(group=group, name=name)
        for route, value in outputs.items():
            row[route] = {mode: scores(prediction, target[..., 3])
                          for mode, prediction in opacity_variants(value[..., 3]).items()}
        rows.append(row)
        print(group, name, flush=True)
    return rows


def summary(rows, route, mode, index):
    return {metric: mean(row[route][mode][metric][index] for row in rows)
            for metric in ('iou', 'precision', 'recall')}


def main(number):
    torch.set_num_threads(2)
    folder = DATA/str(number)
    record = json.loads((folder/'provenance.json').read_text())
    checkpoint = folder/record['checkpoint']
    assert pipeline.training.digest(checkpoint) == record['checkpoint_sha256']
    model = import_module(f'{number:06}').build_model(record['latent_dim'])
    state = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')['state']
    model.load_state_dict(state, assign=True)
    model.eval()
    seen = evaluate(model, seen_comparison.examples())
    modes = tuple(seen[0]['Field'])
    best = {route: max(((mode, i) for mode in modes for i in range(len(THRESHOLDS))),
                       key=lambda setting: summary(seen, route, *setting)['iou']) for route in ROUTES}
    fixed = {route: max(range(len(THRESHOLDS)), key=lambda i: summary(seen, route, 'none', i)['iou'])
             for route in ROUTES}
    print('Selected on seen scenes:', {route: (mode, THRESHOLDS[i]) for route, (mode, i) in best.items()}, flush=True)
    held_out = evaluate(model, held_out_examples())
    baseline = THRESHOLDS.index(.5)
    results = {route: dict(mode=mode, threshold=THRESHOLDS[i],
                          seen_baseline=summary(seen, route, 'none', baseline),
                          seen_calibrated=summary(seen, route, mode, i),
                          held_out_baseline=summary(held_out, route, 'none', baseline),
                          held_out_threshold_only=summary(held_out, route, 'none', fixed[route]),
                          held_out_calibrated=summary(held_out, route, mode, i))
               for route, (mode, i) in best.items()}
    output = dict(experiment=number, checkpoint_sha256=record['checkpoint_sha256'],
                  thresholds=THRESHOLDS, selected=results, seen=seen, held_out=held_out)
    (folder/'opacity-spatial-filter.json').write_text(json.dumps(output, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number', type=int)
    main(parser.parse_args().number)
