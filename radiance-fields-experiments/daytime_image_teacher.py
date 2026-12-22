"""Train the image encoder with direct ground-truth voxel supervision through the frozen decoder."""
from functools import partial
import json

import torch
from torch.nn import functional as F

import latent_growth
import daytime_variants
import overnight_models as models

pipeline=models.pipeline
DATA=pipeline.training.DATA


def build_model(dim, *, variant=None):
    if variant:
        return daytime_variants.build_model(dim,variant=variant)
    return latent_growth.build_model(dim)


def initialize(dim, source, variant=None):
    prior,record=latent_growth.source_state(source)
    assert dim==record['latent_dim']
    model=build_model(dim,variant=variant)
    parent_variant = record['architecture'].get('variant')
    new_image_keys = None
    if parent_variant and variant == parent_variant + '_imageconv':
        new_image_keys = {'image_encoder.0.7.weight', 'image_encoder.0.7.bias'}
    elif parent_variant and variant == parent_variant + '_latentmix':
        new_image_keys = {f'image_encoder.3.{layer}.{part}' for layer in ('down','up') for part in ('weight','bias')}
    if new_image_keys:
        missing, unexpected = model.load_state_dict(prior, strict=False)
        assert set(missing) == new_image_keys and not unexpected
    else:
        model.load_state_dict(prior,strict=True)
    return model


def tversky_loss(prediction, alpha, false_positive_weight):
    axes = (1, 2, 3)
    true_positive = (prediction * alpha).sum(axes)
    false_positive = (prediction * (1 - alpha)).sum(axes)
    false_negative = ((1 - prediction) * alpha).sum(axes)
    denominator = (true_positive + false_positive_weight * false_positive
                   + (1 - false_positive_weight) * false_negative)
    return (1 - true_positive / denominator.clamp_min(1e-6)).mean()


def opacity_gradient_loss(prediction, alpha):
    residual = prediction-alpha
    gradients = []
    for axis in (1, 2, 3):
        span = alpha.shape[axis]-1
        weight = torch.maximum(alpha.narrow(axis,0,span),alpha.narrow(axis,1,span))
        gradients.append((torch.diff(residual,dim=axis).abs()*weight).sum()/weight.sum().clamp_min(1))
    return torch.stack(gradients).mean()


def field_objective(decoded, target, *, tversky_fp, boundary_weight=0.0):
    loss = models.color.voxel_color_loss(decoded, target)
    if tversky_fp is not None:
        loss = loss + .5 * tversky_loss(decoded[..., 3], target[..., 3], tversky_fp)
    if boundary_weight:
        loss = loss + boundary_weight * opacity_gradient_loss(decoded[..., 3], target[..., 3])
    return loss


def image_voxel_loss(model, codes, target, *, tversky_fp=None, boundary_weight=0.0,
                     weight=1.0, multiview_weight=0.0, latent_noise=0.0):
    """Use true cached 64³ RGBA supervision through the frozen voxel decoder."""
    if latent_noise:
        codes = codes + latent_noise * torch.randn_like(codes)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        decoded=model.decode(codes)
    alpha=target[...,3]
    prediction=decoded[...,3]
    opacity=F.binary_cross_entropy(prediction,alpha,weight=1+3*alpha)
    if tversky_fp is None:
        dice=1-2*(prediction*alpha).sum()/(prediction+alpha).sum().clamp_min(1e-6)
    else:
        dice = tversky_loss(prediction, alpha, tversky_fp)
    residual=decoded[...,:3]-target[...,:3]
    rgb=models.color.weighted_error(residual,alpha)
    detail=models.color.color_detail(residual,alpha)
    loss = .5*opacity+.5*dice+.25*rgb+.25*detail
    if boundary_weight:
        loss = loss + boundary_weight * opacity_gradient_loss(prediction, alpha)
    if multiview_weight:
        views = ((0, 0), (90, 0), (0, 90))
        view_loss = []
        for yaw, pitch in views:
            rgb, mask = pipeline.render_field(decoded, yaw, pitch, side=24, steps=32, return_alpha=True)
            with torch.no_grad():
                reference, alpha_view = pipeline.render_field(target, yaw, pitch, side=24, steps=32, return_alpha=True)
            silhouette = F.binary_cross_entropy(mask.clamp(1e-6, 1-1e-6), alpha_view)
            color = ((rgb-reference).abs() * (1 + 3*alpha_view[..., None])).mean()
            view_loss.append(silhouette + color)
        loss = loss + multiview_weight * torch.stack(view_loss).mean()
    return weight * loss


def image_render_loss(model, codes, source, step, *, weight=1.0):
    loss = models.image_render_loss(model, codes, source, step)
    return None if loss is None else weight * loss


def train(number, *, dim, source, variant=None, rate=.00055, field_steps=11639,image_steps=30000,
          image_target_interval=8, image_target_batch=2, image_tversky_fp=None, field_tversky_fp=None,
          image_translation_radius=None, image_latent_weight=None, field_image_code_mix=None,
          image_target_sampling=None, field_boundary_weight=None, field_encoder_frozen=None,
          image_boundary_weight=None, image_voxel_weight=None, image_render_weight=None,
          image_multiview_weight=None, image_latent_noise=None):
    previous=json.loads((DATA/str(source)/'provenance.json').read_text())
    architecture=previous.get('architecture', {})
    if image_translation_radius is None:
        image_translation_radius=architecture.get('image_translation_radius', 0)
    if image_latent_weight is None:
        image_latent_weight=architecture.get('image_latent_weight', 1.0)
    if field_image_code_mix is None:
        field_image_code_mix=architecture.get('field_image_code_mix', 0.0)
    if image_target_sampling is None:
        image_target_sampling=architecture.get('image_target_sampling', 'uniform')
    if field_boundary_weight is None:
        field_boundary_weight=architecture.get('field_boundary_weight', 0.0)
    if field_encoder_frozen is None:
        field_encoder_frozen=architecture.get('field_encoder_frozen', False)
    if image_boundary_weight is None:
        image_boundary_weight = architecture.get('image_boundary_weight', 0.0)
    if image_voxel_weight is None:
        image_voxel_weight = architecture.get('image_voxel_weight', 1.0)
    if image_render_weight is None:
        image_render_weight = architecture.get('image_render_weight', 1.0)
    if image_multiview_weight is None:
        image_multiview_weight = architecture.get('image_multiview_weight', 0.0)
    if image_latent_noise is None:
        image_latent_noise = architecture.get('image_latent_noise', 0.0)
    if min(image_multiview_weight, image_latent_noise) < 0:
        raise ValueError('Multiview weight and latent noise must be nonnegative')
    if image_target_interval < 1 or not 1 <= image_target_batch <= 32:
        raise ValueError('Image voxel targets require a positive interval and batch size from 1 to 32')
    if image_tversky_fp is not None and not 0 < image_tversky_fp < 1:
        raise ValueError('Tversky false-positive weight must lie between zero and one')
    if field_tversky_fp is not None and not 0 < field_tversky_fp < 1:
        raise ValueError('Tversky false-positive weight must lie between zero and one')
    if not 0 <= image_translation_radius < 64 or image_latent_weight < 0:
        raise ValueError('Image translation radius and latent loss weight must be nonnegative')
    if not 0 <= field_image_code_mix <= 1:
        raise ValueError('Field image-code mix must lie between zero and one')
    if image_target_sampling not in ('uniform', 'balanced'):
        raise ValueError('Image target sampling must be uniform or balanced')
    if field_boundary_weight < 0:
        raise ValueError('Field boundary loss weight must be nonnegative')
    if image_boundary_weight < 0 or image_voxel_weight <= 0:
        raise ValueError('Image boundary loss must be nonnegative and voxel loss weight positive')
    if image_render_weight < 0:
        raise ValueError('Image render loss weight must be nonnegative')
    parent_variant = architecture.get('variant')
    assert variant == parent_variant or (parent_variant is not None and variant in
        (parent_variant + '_imageconv', parent_variant + '_latentmix'))
    pipeline.main(
        number=number,dim=dim,model_factory=partial(initialize,source=source,variant=variant),
        encoder_kind='overnight_spatial',host_cache=True,
        extra_field_loss=(models.color.voxel_color_loss if field_tversky_fp is None and not field_boundary_weight else
                          partial(field_objective, tversky_fp=field_tversky_fp, boundary_weight=field_boundary_weight)),
        extra_image_loss=(partial(image_render_loss, weight=image_render_weight) if image_render_weight else None),
        extra_image_target_loss=partial(image_voxel_loss, tversky_fp=image_tversky_fp,
                                        boundary_weight=image_boundary_weight, weight=image_voxel_weight,
                                        multiview_weight=image_multiview_weight, latent_noise=image_latent_noise),
        image_target_interval=image_target_interval,
        image_target_batch=image_target_batch,
        image_translation_radius=image_translation_radius,image_latent_weight=image_latent_weight,
        field_image_code_mix=field_image_code_mix,
        image_target_sampling=image_target_sampling,
        field_encoder_frozen=field_encoder_frozen,
        learning_rate_scale=rate/.0011,field_steps_override=field_steps,image_steps_override=image_steps,
        color_supervision=('Continue the complete voxel and image pipeline; add direct target RGBA, opacity and '
                           f'{"Dice" if image_tversky_fp is None else "per-scene Tversky"} '
                           f'supervision on {image_target_batch} examples through the frozen decoder every '
                           f'{image_target_interval} image steps.'),
        record_extra=dict(baseline=source,prompt_set=previous['prompt_set'],parent_experiment=source,
                          initialization='continuation',architecture=dict(volume=True,grid16=True,chroma=True,
                          image_render=True,dim=dim,rate=rate,variant=variant,image_voxel_supervision=True,
                          field_steps=field_steps,image_steps=image_steps,image_target_interval=image_target_interval,
                          image_target_batch=image_target_batch,image_tversky_fp=image_tversky_fp,
                          field_tversky_fp=field_tversky_fp,image_translation_radius=image_translation_radius,
                          image_latent_weight=image_latent_weight,
                          field_image_code_mix=field_image_code_mix,image_target_sampling=image_target_sampling,
                          field_boundary_weight=field_boundary_weight,field_encoder_frozen=field_encoder_frozen,
                          image_boundary_weight=image_boundary_weight,image_voxel_weight=image_voxel_weight,
                          image_render_weight=image_render_weight, image_multiview_weight=image_multiview_weight,
                          image_latent_noise=image_latent_noise)),
    )
