"""Measure image-encoder objective alignment on deterministic seen examples."""
from statistics import mean

import torch
from torch.nn import functional as F

from daytime_image_teacher import build_model, image_voxel_loss
from overnight_models import image_render_loss
from opacity_calibration import pipeline
from rolling_experiment import BASELINE, append, helpers
import seen_comparison


def main():
    torch.set_num_threads(2)
    record = helpers.read(BASELINE/'provenance.json')
    checkpoint = BASELINE/record['checkpoint']
    assert pipeline.training.digest(checkpoint) == record['checkpoint_sha256']
    model = build_model(record['latent_dim'], variant=record['architecture']['variant'])
    state = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')['state']
    model.load_state_dict(state, assign=True)
    model.requires_grad_(False).eval()
    counts, rows = {}, []
    for group, name, target, rgb in seen_comparison.examples():
        if counts.get(group, 0) >= 3:
            continue
        counts[group] = counts.get(group, 0) + 1
        target = target[None]
        if rgb is None:
            rgb = pipeline.render_field(target, *pipeline.ISO, side=64)[0]
        rgb = rgb[None]
        bg = rgb.new_tensor(pipeline.BACKGROUND)
        pixels = pipeline.quantize(rgb)
        source = torch.where((pixels == pipeline.quantize(bg)).all(-1, keepdim=True), bg, pixels.float()/255)
        code = model.image_code(source).detach().requires_grad_(True)
        expected = model.encode(target).detach()
        losses = dict(latent=F.mse_loss(code, expected), voxel=image_voxel_loss(model, code, target),
                      render=image_render_loss(model, code, source, 4))
        gradients = {key: torch.autograd.grad(value, code)[0].flatten() for key, value in losses.items()}
        norms = {key: float(value.norm()) for key, value in gradients.items()}
        cosines = {f'{a}_{b}': float(F.cosine_similarity(gradients[a],gradients[b],dim=0))
                   for a,b in (('latent','voxel'),('latent','render'),('voxel','render'))}
        row = dict(group=group,name=name,losses={key:float(value.detach()) for key,value in losses.items()},
                   norms=norms,cosines=cosines)
        rows.append(row)
        print(name,norms,cosines,flush=True)
    summary = {kind:{key:mean(row[kind][key] for row in rows) for key in rows[0][kind]}
               for kind in ('losses','norms','cosines')}
    append(dict(event='diagnostic',description='Per-scene alignment of image latent, direct voxel and visible-render training gradients',
                checkpoint_sha256=record['checkpoint_sha256'],summary=summary,scenes=rows,
                note='Nine seen training scenes; gradient norms before batch averaging and supervision intervals.'))
    print(summary,flush=True)


if __name__ == '__main__':
    main()
