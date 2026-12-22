"""Refine image-derived latent codes against their observed RGB view.

The decoder and encoder weights stay frozen. Choose a stopping iteration on
seen scenes, then evaluate only RGB-driven refinement on held-out scenes.
"""
import argparse
from importlib import import_module
import json
from statistics import mean

import torch
import torch.nn.functional as F

from opacity_calibration import DATA, pipeline, held_out_examples
import seen_comparison

ITERATIONS = (0, 4, 8, 16, 32)


def measurements(field, target, source):
    opacity = field[..., 3] >= .5
    occupied = target[..., 3] >= .5
    intersection = (opacity & occupied).sum().item()
    rgb = pipeline.render_field(field, *pipeline.ISO, side=64)
    return dict(iou=intersection / max(1, (opacity | occupied).sum().item()),
                precision=intersection / max(1, opacity.sum().item()),
                recall=intersection / max(1, occupied.sum().item()),
                source_rgb_mae=(rgb-source).abs().mean().item())


def refine(model, target, source):
    with torch.no_grad():
        initial = model.image_code(source).detach()
    code = initial.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([code], lr=.03)
    mask = ((source - source.new_tensor(pipeline.BACKGROUND)).abs().amax(-1) > .03).float()
    results = {}
    for iteration in range(ITERATIONS[-1] + 1):
        field = model.decode(code)
        if iteration in ITERATIONS:
            with torch.no_grad():
                results[iteration] = measurements(field.detach(), target, source)
        if iteration == ITERATIONS[-1]:
            break
        rgb, opacity = pipeline.render_field(field, *pipeline.ISO, side=64, return_alpha=True)
        weight = 1 + 3 * mask
        color = ((rgb-source).abs().mean(-1) * weight).mean()
        silhouette = F.binary_cross_entropy(opacity.clamp(1e-6, 1-1e-6), mask)
        prior = (code-initial).square().mean()
        loss = color + .2 * silhouette + .1 * prior
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return results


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
        result = refine(model, target, source)
        rows.append(dict(group=group, name=name, scores=result))
        print(group, name, {step: round(value['iou'], 4) for step, value in result.items()}, flush=True)
    return rows


def summary(rows, step):
    return {metric: mean(row['scores'][step][metric] for row in rows)
            for metric in ('iou', 'precision', 'recall', 'source_rgb_mae')}


def main(number):
    torch.set_num_threads(4)
    folder = DATA / str(number)
    record = json.loads((folder / 'provenance.json').read_text())
    checkpoint = folder / record['checkpoint']
    assert pipeline.training.digest(checkpoint) == record['checkpoint_sha256']
    model = import_module(f'{number:06}').build_model(record['latent_dim'])
    state = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')['state']
    model.load_state_dict(state, assign=True)
    model.requires_grad_(False).eval()
    seen = evaluate(model, seen_comparison.examples())
    selected = max(ITERATIONS, key=lambda step: summary(seen, step)['iou'])
    print('Stopping iteration selected on seen scenes:', selected, flush=True)
    held_out = evaluate(model, held_out_examples())
    results = dict(experiment=number, checkpoint_sha256=record['checkpoint_sha256'],
                   selected=selected, iterations=ITERATIONS,
                   seen_summary={step: summary(seen, step) for step in ITERATIONS},
                   held_out_summary={step: summary(held_out, step) for step in ITERATIONS},
                   seen=seen, held_out=held_out)
    (folder / 'image-latent-refinement.json').write_text(json.dumps(results, indent=2))
    print(json.dumps({key: results[key] for key in ('selected', 'seen_summary', 'held_out_summary')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number', type=int)
    main(parser.parse_args().number)
