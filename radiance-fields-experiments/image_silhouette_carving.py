"""Evaluate source-image silhouette carving for the canonical image-to-voxel route.

Calibrate occupancy and mask dilation together using seen scenes. The held-out
mask is derived only from the observed RGB input and fixed ISO camera.
"""
import argparse
from importlib import import_module
import json
import math
from statistics import mean

import torch
import torch.nn.functional as F

from opacity_calibration import DATA, THRESHOLDS, pipeline, held_out_examples, scores
import seen_comparison

DILATIONS = (0, 1, 2, 3, 4, 6, 8)


def projection_grid():
    yaw, pitch = map(math.radians, pipeline.ISO)
    right = torch.tensor([math.cos(yaw), 0, -math.sin(yaw)])
    up = torch.tensor([-math.sin(yaw)*math.sin(pitch), math.cos(pitch), -math.cos(yaw)*math.sin(pitch)])
    xyz = torch.stack(torch.meshgrid(*[torch.linspace(-1, 1, 64)]*3, indexing='ij'), dim=-1)
    return torch.stack((xyz @ right, xyz @ up), dim=-1).reshape(1, -1, 1, 2) / 1.08


@torch.inference_mode()
def evaluate(model, examples):
    grid = projection_grid()
    rows = []
    for group, name, target, rgb in examples:
        target = target[None]
        if rgb is None:
            rgb = pipeline.render_field(target, *pipeline.ISO, side=64)[0]
        rgb = rgb[None]
        bg = rgb.new_tensor(pipeline.BACKGROUND)
        pixels = pipeline.quantize(rgb)
        source = torch.where((pixels == pipeline.quantize(bg)).all(-1, keepdim=True), bg, pixels.float()/255)
        opacity = model.decode(model.image_code(source))[..., 3]
        mask = ((source-bg).abs().amax(-1) > .03).float()[:, None]
        variants = {'none': scores(opacity, target[..., 3])}
        for radius in DILATIONS:
            dilated = F.max_pool2d(mask, 2*radius+1, stride=1, padding=radius)
            allowed = F.grid_sample(dilated, grid, align_corners=False, mode='nearest').reshape_as(opacity)
            variants[str(radius)] = scores(opacity * allowed, target[..., 3])
        rows.append(dict(group=group, name=name, variants=variants))
        print(group, name, flush=True)
    return rows


def summary(rows, mode, index):
    return {metric: mean(row['variants'][mode][metric][index] for row in rows)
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
    modes = ['none'] + [str(radius) for radius in DILATIONS]
    best = max(((mode, index) for mode in modes for index in range(len(THRESHOLDS))),
               key=lambda setting: summary(seen, *setting)['iou'])
    print('Selected on seen scenes:', best[0], THRESHOLDS[best[1]], flush=True)
    held_out = evaluate(model, held_out_examples())
    baseline = ('none', THRESHOLDS.index(.5))
    selected = dict(dilation=best[0], threshold=THRESHOLDS[best[1]],
                    seen_baseline=summary(seen, *baseline), seen_calibrated=summary(seen, *best),
                    held_out_baseline=summary(held_out, *baseline), held_out_calibrated=summary(held_out, *best))
    results = dict(experiment=number, checkpoint_sha256=record['checkpoint_sha256'],
                   thresholds=THRESHOLDS, dilations=DILATIONS, selected=selected, seen=seen, held_out=held_out)
    (folder / 'image-silhouette-carving.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(selected, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number', type=int)
    main(parser.parse_args().number)
