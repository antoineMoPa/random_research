"""Measure the decoder's response to controlled random and image-derived latent errors."""
import argparse
from importlib import import_module
import json
from statistics import mean

import torch

from opacity_calibration import DATA, pipeline, held_out_examples
import seen_comparison

NOISE_LEVELS = (.025, .05, .1, .2)
MIXES = (.25, .5, .75)


def geometry(field, target):
    prediction = field[..., 3] >= .5
    reference = target[..., 3] >= .5
    intersection = (prediction & reference).sum().item()
    return dict(iou=intersection/max(1, (prediction | reference).sum().item()),
                precision=intersection/max(1, prediction.sum().item()),
                recall=intersection/max(1, reference.sum().item()))


@torch.inference_mode()
def evaluate(model, examples):
    rows = []
    rng = torch.Generator().manual_seed(154)
    for group, name, target, rgb in examples:
        target = target[None]
        if rgb is None:
            rgb = pipeline.render_field(target, *pipeline.ISO, side=64)[0]
        rgb = rgb[None]
        bg = rgb.new_tensor(pipeline.BACKGROUND)
        pixels = pipeline.quantize(rgb)
        source = torch.where((pixels == pipeline.quantize(bg)).all(-1, keepdim=True), bg, pixels.float()/255)
        field_code = model.encode(target)
        image_code = model.image_code(source)
        error = image_code - field_code
        error_rms = error.square().mean().sqrt()
        noise = torch.randn(field_code.shape, generator=rng)
        noise = noise / noise.square().mean().sqrt()
        variants = {'field': geometry(model.decode(field_code), target),
                    'image': geometry(model.decode(image_code), target),
                    'matched-random': geometry(model.decode(field_code + error_rms*noise), target)}
        for level in NOISE_LEVELS:
            variants[f'noise-{level}'] = geometry(model.decode(field_code + level*noise), target)
        for mix in MIXES:
            variants[f'image-mix-{mix}'] = geometry(model.decode(field_code.lerp(image_code,mix)),target)
            variants[f'matched-random-{mix}'] = geometry(model.decode(field_code + mix*error_rms*noise),target)
        rows.append(dict(group=group,name=name,error_rms=float(error_rms),
                         field_rms=float(field_code.square().mean().sqrt()),variants=variants))
        print(group,name,'latent RMS',round(float(error_rms),4),flush=True)
    return rows


def summarize(rows):
    return dict(error_rms=mean(row['error_rms'] for row in rows),
                field_rms=mean(row['field_rms'] for row in rows),
                variants={name:{metric:mean(row['variants'][name][metric] for row in rows)
                                for metric in ('iou','precision','recall')}
                          for name in rows[0]['variants']})


def main(number):
    torch.set_num_threads(2)
    folder=DATA/str(number)
    record=json.loads((folder/'provenance.json').read_text())
    checkpoint=folder/record['checkpoint']
    assert pipeline.training.digest(checkpoint)==record['checkpoint_sha256']
    if isinstance(number, str):
        from daytime_image_teacher import build_model
        model = build_model(record['latent_dim'], variant=record['architecture']['variant'])
    else:
        model=import_module(f'{number:06}').build_model(record['latent_dim'])
    state=torch.load(checkpoint,weights_only=True,mmap=True,map_location='cpu')['state']
    model.load_state_dict(state,assign=True)
    model.eval()
    seen=evaluate(model,seen_comparison.examples())
    held_out=evaluate(model,held_out_examples())
    results=dict(experiment=number,checkpoint_sha256=record['checkpoint_sha256'],
                 seen_summary=summarize(seen),held_out_summary=summarize(held_out),seen=seen,held_out=held_out)
    (folder/'latent-noise-probe.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results['held_out_summary'],indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number',type=int)
    main(parser.parse_args().number)
