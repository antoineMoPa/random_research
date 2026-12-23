"""Test source-conditioned voxel feedback and denoising with frozen accepted weights."""
import argparse
from statistics import mean

import torch
from torch.nn import functional as F

from daytime_image_teacher import build_model
from daytime_variants import SpatialDenoise
from daytime_fresh import fresh_objects
from latent_noise_probe import geometry
from opacity_calibration import held_out_examples, pipeline
from rolling_experiment import BASELINE, append, helpers
import seen_comparison


def rgb_error(field, target):
    weight = target[..., 3:4]
    return float(((field[..., :3] - target[..., :3]).abs() * weight).sum() / (3 * weight.sum()).clamp_min(1))


def measure(field, target, source):
    rgb = pipeline.render_field(field, *pipeline.ISO, side=64)
    return dict(**geometry(field, target), rgb_mae=rgb_error(field, target),
                source_mae=float((rgb-source).abs().mean()))


def source_image(target, source):
    if source is None:
        source = pipeline.render_field(target, *pipeline.ISO, side=64)[0]
    source = source[None]
    bg = source.new_tensor(pipeline.BACKGROUND)
    pixels = pipeline.quantize(source)
    return torch.where((pixels == pipeline.quantize(bg)).all(-1, keepdim=True), bg, pixels.float()/255)


def denoise(field, strength):
    return SpatialDenoise(strength).to(field.device)(field)


def optimize(field, source, *, use_multiview, steps=8):
    original = field.detach()
    logits = torch.logit(original.clamp(.002, .998)).detach().requires_grad_(True)
    optimizer = torch.optim.Adam([logits], lr=.12)
    mask = ((source-source.new_tensor(pipeline.BACKGROUND)).abs().amax(-1) > .03).float()
    views = ((0, 0), (90, 0), (0, 90))
    with torch.no_grad():
        references = [pipeline.render_field(original, *view, side=24, steps=32, return_alpha=True)
                      for view in views] if use_multiview else []
    results = {}
    for step in range(1, steps+1):
        prediction = logits.sigmoid()
        rgb, alpha = pipeline.render_field(prediction, *pipeline.ISO, side=64, return_alpha=True)
        source_loss = ((rgb-source).abs().mean(-1)*(1+3*mask)).mean()
        silhouette = F.binary_cross_entropy(alpha.clamp(1e-6, 1-1e-6), mask)
        proximity = (prediction-original).abs().mean()
        loss = source_loss + .2*silhouette + 2*proximity
        if use_multiview:
            consistent = []
            for view, (reference, target_alpha) in zip(views, references, strict=True):
                new_rgb, new_alpha = pipeline.render_field(prediction, *view, side=24, steps=32, return_alpha=True)
                consistent.append((new_rgb-reference).abs().mean() + (new_alpha-target_alpha).abs().mean())
            loss = loss + .5*torch.stack(consistent).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (2, 4, 8):
            results[step] = logits.detach().sigmoid()
    return results


def symmetry_variants(field, target):
    """Compare conditional horizontal mirror blending and actual rotated views."""
    candidates = {'baseline':field}
    opacity = field[..., 3] >= .5
    self_symmetry = {}
    for axis in (1, 3):
        mirrored = opacity.flip((axis,))
        self_symmetry[axis] = float((opacity & mirrored).sum()/(opacity | mirrored).sum().clamp_min(1))
    axis = max(self_symmetry, key=self_symmetry.get)
    alpha = field[..., 3:4]
    premultiplied = field[..., :3]*alpha
    for confidence in (.4, .6, .8):
        for strength in (.25, .5):
            value = field
            if self_symmetry[axis] >= confidence:
                new_alpha = alpha.lerp(alpha.flip((axis,)), strength)
                rgb = premultiplied.lerp(premultiplied.flip((axis,)), strength)/new_alpha.clamp_min(1e-5)
                value = torch.cat((rgb.clamp(0, 1), new_alpha), dim=-1)
            candidates[f'mirror-{confidence}-{strength}'] = value
    references = [pipeline.render_field(target, *camera, side=32, steps=32, return_alpha=True)
                  for camera in pipeline.NOVEL]
    scores = {}
    for name,value in candidates.items():
        silhouettes, colors = [], []
        for camera,(reference, mask) in zip(pipeline.NOVEL,references,strict=True):
            rgb, alpha_view = pipeline.render_field(value, *camera, side=32, steps=32, return_alpha=True)
            predicted, occupied = alpha_view>=.5, mask>=.5
            silhouettes.append(float((predicted & occupied).sum()/(predicted | occupied).sum().clamp_min(1)))
            colors.append(float((rgb-reference).abs().mean()))
        scores[name] = dict(**geometry(value,target), rgb_mae=rgb_error(value,target),
                            novel_silhouette_iou=mean(silhouettes), novel_rgb_mae=mean(colors))
    return dict(axis=axis, self_symmetry=self_symmetry, scores=scores)


def background_noise(model, source, target, generator):
    """Alter only exact matte pixels, preserving the observed object and voxel target."""
    bg = source.new_tensor(pipeline.BACKGROUND)
    matte = (pipeline.quantize(source) == pipeline.quantize(bg)).all(-1, keepdim=True)
    noise = torch.randn(source.shape, device=source.device, generator=generator)
    variants = {
        'dark-noise-0.05': (bg + .05*noise).clamp(0, 1),
        'dark-noise-0.15': (bg + .15*noise).clamp(0, 1),
        'uniform-noise': torch.rand(source.shape, device=source.device, generator=generator),
        'stripes': (.1 + .7*(torch.arange(64, device=source.device)//8 % 2).float())[None, None, :, None].expand_as(source),
        'white background': torch.ones_like(source),
        'solid color': torch.rand((1,1,1,3),device=source.device,generator=generator).expand_as(source),
        'smooth texture': F.interpolate(torch.rand((1,3,4,4),device=source.device,generator=generator),
                                        size=(64,64),mode='bilinear',align_corners=False).movedim(1,-1),
    }
    results = {}
    for name, texture in variants.items():
        altered = torch.where(matte, texture, source)
        field = model.image_field(altered)
        results[name] = dict(**geometry(field, target), rgb_mae=rgb_error(field, target))
    return results


def evaluate(model, examples, device):
    rows = []
    noise_generator = torch.Generator(device=device).manual_seed(20261222)
    for group, name, target, rgb in examples:
        target = target[None].to(device)
        source = source_image(target, rgb.to(device) if rgb is not None else None)
        with torch.no_grad():
            code = model.image_code(source)
            field = model.decode_image(code, source).detach()
            candidates = {'baseline': field}
            for strength in (.15, .3, .5):
                candidates[f'denoise-{strength}'] = denoise(field, strength)
            # Decode, re-encode the generated field, and blend toward the voxel manifold.
            reconstructed = model.encode(field)
            for mix in (.25, .5):
                candidates[f'round-trip-{mix}'] = model.decode_image(code.lerp(reconstructed, mix), source)
        for use_multiview in (False, True):
            label = 'source+multiview' if use_multiview else 'source'
            for step, result in optimize(field, source, use_multiview=use_multiview).items():
                candidates[f'{label}-{step}'] = result
        with torch.no_grad():
            scores = {key:measure(value, target, source) for key,value in candidates.items()}
            noise_scores = background_noise(model, source, target, noise_generator)
            mirror_scores = symmetry_variants(field, target)
        rows.append(dict(group=group, name=name, scores=scores, background_noise=noise_scores, symmetry=mirror_scores))
        print(group, name, {key:round(value['iou'], 3) for key,value in scores.items()}, flush=True)
    return rows


def summarize(rows):
    return {key:{metric:mean(row['scores'][key][metric] for row in rows)
                 for metric in rows[0]['scores'][key]} for key in rows[0]['scores']}


def fresh_examples():
    objects, _ = fresh_objects()
    for obj in objects:
        field = pipeline.surface_field(obj, 64, samples=640000, seed=731565)
        source, _ = pipeline.target_images(obj, 64, (pipeline.ISO,))
        yield 'Fresh', obj['spec']['name'], field, source[0]


def main(device):
    record = helpers.read(BASELINE/'provenance.json')
    checkpoint = BASELINE/record['checkpoint']
    assert pipeline.training.digest(checkpoint)==record['checkpoint_sha256']
    model = build_model(record['latent_dim'], variant=record['architecture']['variant'])
    model.load_state_dict(torch.load(checkpoint, mmap=True, weights_only=True, map_location='cpu')['state'], assign=True)
    model.requires_grad_(False).eval().to(device)
    torch.set_num_threads(2)
    seen = evaluate(model, seen_comparison.examples(), device)
    seen_summary = summarize(seen)
    selected = max(seen_summary, key=lambda key:seen_summary[key]['iou'])
    print('Selected on seen:', selected, flush=True)
    held = evaluate(model, held_out_examples(), device)
    fresh = evaluate(model, fresh_examples(), device)
    summary = {'seen':seen_summary, 'held_out':summarize(held), 'fresh':summarize(fresh)}
    append(dict(event='diagnostic', description='Decoded-voxel denoising and original-image feedback with multiview consistency',
                checkpoint_sha256=record['checkpoint_sha256'], selected=selected, summary=summary,
                scenes=dict(seen=seen, held_out=held, fresh=fresh),
                status=f'Seen-selected {selected}; held-out IoU {summary["held_out"][selected]["iou"]:.3f} vs {summary["held_out"]["baseline"]["iou"]:.3f}'))
    background_summary = {}
    for cohort, rows in (('seen', seen), ('held_out', held), ('fresh', fresh)):
        background_summary[cohort] = {'clean':{metric:mean(row['scores']['baseline'][metric] for row in rows)
                                              for metric in ('iou','precision','recall','rgb_mae')}}
        for name in rows[0]['background_noise']:
            background_summary[cohort][name] = {metric:mean(row['background_noise'][name][metric] for row in rows)
                                                for metric in rows[0]['background_noise'][name]}
    held_scores = background_summary['held_out']
    append(dict(event='diagnostic', description='Accepted model robustness to noisy source backgrounds',
                checkpoint_sha256=record['checkpoint_sha256'], summary=background_summary,
                status=f"Held-out voxel IoU: clean {held_scores['clean']['iou']:.3f}; dark noise 0.05 {held_scores['dark-noise-0.05']['iou']:.3f}; dark noise 0.15 {held_scores['dark-noise-0.15']['iou']:.3f}; uniform {held_scores['uniform-noise']['iou']:.3f}"))
    mirror_summary = {
        cohort:{name:{metric:mean(row['symmetry']['scores'][name][metric] for row in rows)
                      for metric in rows[0]['symmetry']['scores'][name]}
                for name in rows[0]['symmetry']['scores']}
        for cohort,rows in (('seen',seen),('held_out',held),('fresh',fresh))}
    selected_mirror = max(mirror_summary['seen'], key=lambda name:mirror_summary['seen'][name]['iou'])
    held_mirror = mirror_summary['held_out']
    append(dict(event='diagnostic', description='Conditional horizontal symmetry and novel camera views',
                checkpoint_sha256=record['checkpoint_sha256'], selected=selected_mirror, summary=mirror_summary,
                status=f"Seen-selected {selected_mirror}; held-out voxel IoU {held_mirror[selected_mirror]['iou']:.3f} vs {held_mirror['baseline']['iou']:.3f}; novel silhouette {held_mirror[selected_mirror]['novel_silhouette_iou']:.3f} vs {held_mirror['baseline']['novel_silhouette_iou']:.3f}"))
    print(summary, background_summary, mirror_summary, flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    main(parser.parse_args().device)
