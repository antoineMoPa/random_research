"""Evaluate translated-image test-time ensembles with inverse voxel shifts."""
import argparse
from importlib import import_module
import json
import math
from statistics import mean

import torch
import torch.nn.functional as F

from opacity_calibration import DATA, THRESHOLDS, pipeline, held_out_examples, scores
import seen_comparison

RADII = (1, 2, 4)


def camera_geometry(device=None):
    yaw, pitch = map(math.radians, pipeline.ISO)
    right = torch.tensor([math.cos(yaw), 0, -math.sin(yaw)], device=device)
    up = torch.tensor([-math.sin(yaw)*math.sin(pitch), math.cos(pitch), -math.cos(yaw)*math.sin(pitch)], device=device)
    axes = torch.linspace(-1, 1, 64, device=device)
    xyz = torch.stack(torch.meshgrid(axes, axes, axes, indexing='ij'), dim=-1)
    return right, up, xyz


def shifted_image(source, dx, dy, background):
    shifted = torch.roll(source, shifts=(dy, dx), dims=(1, 2))
    if dx > 0:
        shifted[:, :, :dx] = background
    if dx < 0:
        shifted[:, :, dx:] = background
    if dy > 0:
        shifted[:, :dy] = background
    if dy < 0:
        shifted[:, dy:] = background
    return shifted


def ensemble_field(model, source, radius, initial=None):
    """Align five decoded fields and average their opacity and premultiplied RGB."""
    if initial is None:
        initial = model.decode(model.image_code(source))
    if radius == 0:
        return initial
    right, up, xyz = camera_geometry(source.device)
    bg = source.new_tensor(pipeline.BACKGROUND)
    alpha = initial[..., 3:4]
    aggregate = torch.cat((initial[..., :3] * alpha, alpha), dim=-1)
    for dx, dy in ((radius, 0), (-radius, 0), (0, radius), (0, -radius)):
        shifted = shifted_image(source, dx, dy, bg)
        decoded = model.decode(model.image_code(shifted))
        alpha = decoded[..., 3:4]
        mass = torch.cat((decoded[..., :3] * alpha, alpha), dim=-1)
        world_shift = (dx * right + dy * up) * (2.16 / 64)
        grid = (xyz + world_shift)[..., [2, 1, 0]][None].expand(len(source), -1, -1, -1, -1)
        aligned = F.grid_sample(mass.movedim(-1, 1), grid, align_corners=True).movedim(1, -1)
        aggregate += aligned
    alpha = aggregate[..., 3:4]
    return torch.cat((aggregate[..., :3] / alpha.clamp_min(1e-6), alpha / 5), dim=-1)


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
        initial = model.decode(model.image_code(source))
        variants = {'0': scores(initial[..., 3], target[..., 3])}
        for radius in RADII:
            field = ensemble_field(model, source, radius, initial)
            variants[str(radius)] = scores(field[..., 3], target[..., 3])
        rows.append(dict(group=group, name=name, variants=variants))
        print(group, name, {radius: round(variants[str(radius)]['iou'][9], 4) for radius in (0, *RADII)}, flush=True)
    return rows


def summary(rows, radius, index):
    return {metric: mean(row['variants'][str(radius)][metric][index] for row in rows)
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
    best = max(((radius, i) for radius in (0, *RADII) for i in range(len(THRESHOLDS))),
               key=lambda setting: summary(seen, *setting)['iou'])
    print('Selected on seen scenes:', best[0], THRESHOLDS[best[1]], flush=True)
    held_out = evaluate(model, held_out_examples())
    baseline = (0, THRESHOLDS.index(.5))
    selected = dict(radius=best[0], threshold=THRESHOLDS[best[1]],
                    seen_baseline=summary(seen, *baseline), seen_calibrated=summary(seen, *best),
                    held_out_baseline=summary(held_out, *baseline), held_out_calibrated=summary(held_out, *best))
    results = dict(experiment=number, checkpoint_sha256=record['checkpoint_sha256'],
                   thresholds=THRESHOLDS, radii=RADII, selected=selected, seen=seen, held_out=held_out)
    (folder / 'image-translation-ensemble.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(selected, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number', type=int)
    main(parser.parse_args().number)
