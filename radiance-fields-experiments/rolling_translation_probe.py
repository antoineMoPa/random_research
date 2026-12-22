"""Measure reconstruction invariance to input translations against canonical voxel targets."""
from statistics import mean

import torch

from daytime_image_teacher import build_model
from image_translation_ensemble import shifted_image
from latent_noise_probe import geometry
from opacity_calibration import pipeline, held_out_examples
from rolling_experiment import BASELINE, CANDIDATE, append, helpers

RADII = (2, 4)


@torch.inference_mode()
def evaluate(folder):
    record = helpers.read(folder/'provenance.json')
    checkpoint = folder/record['checkpoint']
    assert pipeline.training.digest(checkpoint) == record['checkpoint_sha256']
    model = build_model(record['latent_dim'], variant=record['architecture']['variant'])
    model.load_state_dict(torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')['state'], assign=True)
    model.eval()
    rows = []
    for group, name, target, rgb in held_out_examples():
        target = target[None]
        if rgb is None:
            rgb = pipeline.render_field(target, *pipeline.ISO, side=64)[0]
        rgb = rgb[None]
        bg = rgb.new_tensor(pipeline.BACKGROUND)
        pixels = pipeline.quantize(rgb)
        source = torch.where((pixels == pipeline.quantize(bg)).all(-1, keepdim=True), bg, pixels.float()/255)
        initial = model.image_code(source)
        row = dict(group=group, name=name, canonical=geometry(model.decode(initial), target), shifts={})
        for radius in RADII:
            measurements = []
            for dx, dy in ((radius,0),(-radius,0),(0,radius),(0,-radius)):
                code = model.image_code(shifted_image(source,dx,dy,bg))
                result = geometry(model.decode(code),target)
                result['code_drift_rms'] = float((code-initial).square().mean().sqrt())
                measurements.append(result)
            row['shifts'][str(radius)] = {key:mean(x[key] for x in measurements) for key in measurements[0]}
        rows.append(row)
        print(folder.name, name, row['shifts']['2']['iou'], flush=True)
    summary = dict(canonical={key:mean(row['canonical'][key] for row in rows) for key in rows[0]['canonical']},
                   shifts={str(radius):{key:mean(row['shifts'][str(radius)][key] for row in rows)
                                        for key in rows[0]['shifts'][str(radius)]} for radius in RADII})
    return dict(checkpoint_sha256=record['checkpoint_sha256'], summary=summary, scenes=rows)


def main():
    torch.set_num_threads(2)
    candidate = helpers.read(CANDIDATE/'provenance.json')
    before = evaluate(BASELINE)
    after = evaluate(CANDIDATE)
    assert candidate['checkpoint_sha256']==after['checkpoint_sha256']
    assert [(r['group'],r['name']) for r in before['scenes']]==[(r['group'],r['name']) for r in after['scenes']]
    append(dict(event='diagnostic',description='Image translation invariance at two and four pixels',
                baseline=before,experiment=after, note='The target voxel grid stays canonical; four directions per radius.'))
    print('Baseline',before['summary'],'Experiment',after['summary'],flush=True)


if __name__ == '__main__':
    main()
