"""Measure opacity calibration of a retained checkpoint on CPU.

Select each route's threshold using only sampled training scenes, then measure
its precision, recall and IoU on the standard held-out scenes.
"""
import argparse
from importlib import import_module
import json
from statistics import mean, median

import torch

import seen_comparison

pipeline = seen_comparison.pipeline
DATA = pipeline.training.DATA
THRESHOLDS = [i / 20 for i in range(1, 20)]
ROUTES = ('Field', 'Image')


def held_out_examples():
    corpus, _, _, _ = pipeline.scenes.data.expanded_corpus()
    objects = [(name, obj) for group, name, obj in pipeline.cohorts(pipeline.training.ROOT, corpus.base)
               if group == 'unseen']
    names = [name for name, _ in objects]
    fields = [pipeline.surface_field(obj, 64, samples=640000, seed=731565) for _, obj in objects]
    for (name, obj), field in zip(objects, fields, strict=True):
        rgb, _ = pipeline.target_images(obj, 64, (pipeline.ISO,))
        yield 'Singles', name, field, rgb[0]
    for index, name in enumerate(names):
        other = (index + 1) % len(names)
        field = pipeline.fields.compose(pipeline.fields.sparse(fields[index]),
                                        pipeline.fields.sparse(fields[other]), index * 2.39996)
        yield 'Pairs', f'{name} + {names[other]}', field, None
    for group, name, field in pipeline.scenes.unseen_quads(names, fields):
        yield group, name, field, None


def scores(prediction, target):
    occupied = target >= .5
    predicted = prediction.flatten()[:, None] >= prediction.new_tensor(THRESHOLDS)
    occupied = occupied.flatten()[:, None]
    intersection = (predicted & occupied).sum(0).float()
    union = (predicted | occupied).sum(0).float()
    return dict(iou=(intersection / union.clamp_min(1)).tolist(),
                precision=(intersection / predicted.sum(0).clamp_min(1)).tolist(),
                recall=(intersection / occupied.sum().clamp_min(1)).tolist())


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
            row[route] = scores(value[..., 3], target[..., 3])
            row[route]['density'] = float(value[..., 3].mean())
        rows.append(row)
        print(group, name, flush=True)
    return rows


def summarize(rows, route, index):
    return {metric: mean(row[route][metric][index] for row in rows)
            for metric in ('iou', 'precision', 'recall')}


def density_fit(rows, route):
    cutoff = median(row[route]['density'] for row in rows)
    low = [row for row in rows if row[route]['density'] <= cutoff]
    high = [row for row in rows if row[route]['density'] > cutoff]
    fixed = max(range(len(THRESHOLDS)), key=lambda i: summarize(rows, route, i)['iou'])
    indices = [max(range(len(THRESHOLDS)), key=lambda i: summarize(subset, route, i)['iou'])
               if subset else fixed for subset in (low, high)]
    return cutoff, indices, fixed


def density_summary(rows, route, cutoff, indices):
    return {metric: mean(row[route][metric][indices[int(row[route]['density'] > cutoff)]] for row in rows)
            for metric in ('iou', 'precision', 'recall')}


def density_calibration(seen, held_out, route):
    # Compare the additional calibration freedom out of sample within the seen cohort.
    cv_adaptive, cv_fixed = [], []
    for i, validation in enumerate(seen):
        fit = seen[:i] + seen[i+1:]
        cutoff, indices, fixed = density_fit(fit, route)
        cv_adaptive.append(density_summary([validation], route, cutoff, indices)['iou'])
        cv_fixed.append(validation[route]['iou'][fixed])
    cutoff, indices, fixed = density_fit(seen, route)
    return dict(density_cutoff=cutoff, thresholds=[THRESHOLDS[i] for i in indices],
                fixed_threshold=THRESHOLDS[fixed],
                seen_cv_adaptive_iou=mean(cv_adaptive), seen_cv_fixed_iou=mean(cv_fixed),
                selected_by_seen_cv=mean(cv_adaptive)>mean(cv_fixed),
                held_out_fixed=summarize(held_out, route, fixed),
                held_out_adaptive=density_summary(held_out, route, cutoff, indices))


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
    selected = {route: max(range(len(THRESHOLDS)), key=lambda i: summarize(seen, route, i)['iou'])
                for route in ROUTES}
    print('Selected on seen scenes:', {r: THRESHOLDS[i] for r, i in selected.items()}, flush=True)
    held_out = evaluate(model, held_out_examples())
    baseline = THRESHOLDS.index(.5)
    summary = {route: dict(threshold=THRESHOLDS[i],
                           seen_baseline=summarize(seen, route, baseline),
                           seen_calibrated=summarize(seen, route, i),
                           held_out_baseline=summarize(held_out, route, baseline),
                           held_out_calibrated=summarize(held_out, route, i))
               for route, i in selected.items()}
    result = dict(experiment=number, checkpoint_sha256=record['checkpoint_sha256'],
                  thresholds=THRESHOLDS, selection='mean seen voxel IoU', summary=summary,
                  density_calibration={route: density_calibration(seen, held_out, route) for route in ROUTES},
                  seen=seen, held_out=held_out)
    path = folder / 'opacity-calibration.json'
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number', type=int)
    main(parser.parse_args().number)
