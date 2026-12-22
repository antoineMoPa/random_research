"""Validate the RGB voxel translation ensemble on the independent fresh cohort."""
import argparse
from importlib import import_module
import json
from statistics import mean

import torch

from daytime_fresh import fresh_objects
from image_translation_ensemble import ensemble_field
from opacity_calibration import DATA, pipeline


def metrics(value, target, masks, threshold):
    opacity = value[..., 3] >= threshold
    occupied = target[..., 3] >= .5
    intersection = (opacity & occupied).sum().item()
    silhouettes = []
    for camera, mask in zip(pipeline.NOVEL, masks, strict=True):
        _, alpha = pipeline.render_field(value, *camera, side=64, return_alpha=True)
        pred = alpha >= .5
        truth = mask >= .5
        silhouettes.append((pred & truth).sum().item() / max(1, (pred | truth).sum().item()))
    return dict(iou=intersection / max(1, (opacity | occupied).sum().item()),
                precision=intersection / max(1, opacity.sum().item()),
                recall=intersection / max(1, occupied.sum().item()),
                silhouette_iou=mean(silhouettes),
                rgb_mae=float(((value[..., :3]-target[..., :3]).abs().mean(-1)*target[..., 3]).sum()/target[..., 3].sum()))


@torch.inference_mode()
def main(number):
    torch.set_num_threads(2)
    folder = DATA / str(number)
    record = json.loads((folder/'provenance.json').read_text())
    calibration = json.loads((folder/'image-translation-ensemble.json').read_text())
    assert calibration['checkpoint_sha256'] == record['checkpoint_sha256']
    selected = calibration['selected']
    field_calibration = json.loads((folder/'opacity-calibration.json').read_text())
    assert field_calibration['checkpoint_sha256'] == record['checkpoint_sha256']
    field_threshold = field_calibration['summary']['Field']['threshold']
    checkpoint = folder/record['checkpoint']
    assert pipeline.training.digest(checkpoint) == record['checkpoint_sha256']
    if isinstance(number, str):
        from daytime_image_teacher import build_model
        model = build_model(record['latent_dim'], variant=record['architecture']['variant'])
    else:
        model = import_module(f'{number:06}').build_model(record['latent_dim'])
    state = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')['state']
    model.load_state_dict(state, assign=True)
    model.eval()
    objects, audit = fresh_objects()
    rows = []
    for obj in objects:
        target = pipeline.surface_field(obj, 64, samples=640000, seed=731565)[None]
        source, _ = pipeline.target_images(obj, 64, (pipeline.ISO,))
        _, masks = pipeline.target_images(obj, 64, pipeline.NOVEL)
        bg = source.new_tensor(pipeline.BACKGROUND)
        pixels = pipeline.quantize(source)
        source = torch.where((pixels == pipeline.quantize(bg)).all(-1, keepdim=True), bg, pixels.float()/255)
        initial = model.decode(model.image_code(source))
        ensemble = ensemble_field(model, source, selected['radius'], initial)
        field = model.decode(model.encode(target))
        row = dict(name=obj['spec']['name'], baseline=metrics(initial, target, masks, .5),
                   threshold_only=metrics(initial, target, masks, selected['threshold']),
                   ensemble=metrics(ensemble, target, masks, .5),
                   calibrated=metrics(ensemble, target, masks, selected['threshold']),
                   field_baseline=metrics(field, target, masks, .5),
                   field_calibrated=metrics(field, target, masks, field_threshold))
        rows.append(row)
        print(row, flush=True)
    summary = {route: {metric: mean(row[route][metric] for row in rows) for metric in rows[0][route]}
               for route in ('baseline', 'threshold_only', 'ensemble', 'calibrated', 'field_baseline', 'field_calibrated')}
    result = dict(experiment=number, checkpoint_sha256=record['checkpoint_sha256'], audit=audit,
                  radius=selected['radius'], threshold=selected['threshold'], field_threshold=field_threshold,
                  summary=summary, scenes=rows)
    (folder/'image-ensemble-fresh.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number', type=int)
    main(parser.parse_args().number)
