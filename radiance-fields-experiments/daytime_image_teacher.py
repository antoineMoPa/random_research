"""Train the image encoder with direct ground-truth voxel supervision through the frozen decoder."""
from functools import partial
import json
import math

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
    elif parent_variant and variant == parent_variant + '_viewfeedback':
        index = len(model.image_encoder[0]) - 2
        new_image_keys = {f'image_encoder.0.{index}.{layer}.{part}'
                          for layer in ('view_head', 'feedback') for part in ('weight', 'bias')}
    elif parent_variant and variant == parent_variant + '_denoise':
        index = len(model.image_encoder) - 1
        new_image_keys = {f'image_encoder.{index}.{layer}.{part}'
                          for layer in ('denoise_down', 'denoise_up') for part in ('weight', 'bias')}
    elif parent_variant and variant == parent_variant + '_sourcefeedback':
        new_image_keys = {f'image_feedback.{layer}.{part}'
                          for layer in ('down', 'up') for part in ('weight', 'bias')}
    elif parent_variant and variant == parent_variant + '_latentviews':
        new_image_keys = {f'latent_view_feedback.{layer}.{part}'
                          for layer in ('view_down', 'view_up', 'field_down', 'field_up') for part in ('weight', 'bias')}
    elif parent_variant and variant == parent_variant + '_spatialdenoise':
        new_image_keys = {'image_denoise.strength'}
    elif parent_variant and variant == parent_variant + '_globalviewfeedback':
        index = len(model.image_encoder[0]) - 2
        layers = ['global_down', 'global_up']
        if '_viewfeedback' not in parent_variant:
            layers.extend(('view_head', 'feedback'))
        new_image_keys = {f'image_encoder.0.{index}.{layer}.{part}'
                          for layer in layers for part in ('weight', 'bias')}
    elif parent_variant and variant == parent_variant + '_sourcewide':
        layers = ('down', 'up')
        if any(suffix in parent_variant for suffix in ('_sourcefeedback', '_sourceresidual')):
            keys = {'image_feedback.down.weight', 'image_feedback.down.bias', 'image_feedback.up.weight'}
            new_image_keys = keys
            with torch.no_grad():
                model.image_feedback.up.weight.zero_()
                width = prior['image_feedback.down.bias'].numel()
                model.image_feedback.down.weight[:width].copy_(prior['image_feedback.down.weight'])
                model.image_feedback.down.bias[:width].copy_(prior['image_feedback.down.bias'])
                model.image_feedback.up.weight[:, :width].copy_(prior['image_feedback.up.weight'])
            prior = {key:value for key,value in prior.items() if key not in keys}
        else:
            new_image_keys = {f'image_feedback.{layer}.{part}' for layer in layers for part in ('weight', 'bias')}
    elif parent_variant and variant == parent_variant + '_sourceresidual':
        if any(suffix in parent_variant for suffix in ('_sourcefeedback', '_sourcewide')):
            new_image_keys = {'image_feedback.down.weight'}
            with torch.no_grad():
                model.image_feedback.down.weight.zero_()
                previous = prior['image_feedback.down.weight']
                model.image_feedback.down.weight[:, :previous.shape[1]].copy_(previous)
            prior = {key:value for key,value in prior.items() if key not in new_image_keys}
        else:
            new_image_keys = {f'image_feedback.{layer}.{part}'
                              for layer in ('down', 'up') for part in ('weight', 'bias')}
    elif parent_variant and variant == parent_variant + '_sixviews':
        index = len(model.image_encoder[0])-2
        prefix = f'image_encoder.0.{index}.'
        module = model.image_encoder[0][index]
        new_image_keys = {prefix+'view_head.weight',prefix+'view_head.bias',prefix+'feedback.weight'}
        if hasattr(module, 'global_up'):
            new_image_keys.update((prefix+'global_up.weight',prefix+'global_up.bias'))
        with torch.no_grad():
            old_channels = prior[prefix+'view_head.bias'].numel()
            module.view_head.weight[:old_channels].copy_(prior[prefix+'view_head.weight'])
            module.view_head.bias[:old_channels].copy_(prior[prefix+'view_head.bias'])
            module.feedback.weight.zero_()
            module.feedback.weight[:, :old_channels].copy_(prior[prefix+'feedback.weight'])
            if hasattr(module,'global_up'):
                count = prior[prefix+'global_up.bias'].numel()
                module.global_up.weight[:count].copy_(prior[prefix+'global_up.weight'])
                module.global_up.bias[:count].copy_(prior[prefix+'global_up.bias'])
        prior = {key:value for key,value in prior.items() if key not in new_image_keys}
    elif parent_variant and variant == parent_variant + '_previewvoxel':
        new_image_keys = {f'pre_view_voxel.{layer}.{part}' for layer in ('field_down','field_up') for part in ('weight','bias')}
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


def projected_depth(field, yaw, pitch, side=32, steps=32):
    """Opacity-weighted expected surface depth for a calibrated orthographic view."""
    from radiance_cycle.core import ray_samples
    xyz, delta = ray_samples(yaw,pitch,side,steps,field.device)
    grid=xyz[..., [2,1,0]].reshape(1,side,side,steps,3).expand(len(field),-1,-1,-1,-1)
    values=F.grid_sample(field[...,3].unsqueeze(1),grid,align_corners=True,padding_mode='zeros')[:,0]
    sigma=-torch.log1p(-values.clamp(0,1-1e-6))/(2/(field.shape[1]-1))
    alpha=-torch.expm1(-sigma*delta.reshape(1,side,side,1))
    trans=torch.cumprod(torch.cat((torch.ones_like(alpha[...,:1]),1-alpha+1e-10),dim=-1),dim=-1)
    weights=alpha*trans[...,:-1]
    yaw,pitch=math.radians(yaw),math.radians(pitch)
    forward=xyz.new_tensor([-math.sin(yaw)*math.cos(pitch),-math.sin(pitch),-math.cos(yaw)*math.cos(pitch)])
    distance=(xyz@forward).reshape(1,side,side,steps)/math.sqrt(3)
    opacity=weights.sum(-1)
    return (weights*distance).sum(-1)/opacity.clamp_min(1e-6),opacity


def symmetry_loss(prediction, alpha):
    """Encourage matching occupancy across axes where the true shape is symmetric."""
    losses = []
    axes = (1, 2, 3)
    for axis in axes:
        reflected = alpha.flip((axis,))
        union = torch.maximum(alpha, reflected)
        overlap = torch.minimum(alpha, reflected)
        target_symmetry = overlap.sum(axes) / union.sum(axes).clamp_min(1e-6)
        confidence = ((target_symmetry-.5)/.5).clamp(0, 1)
        weight = (1-(alpha-reflected).abs()) * (1+3*union)
        discrepancy = (prediction-prediction.flip((axis,))).abs()
        per_scene = (discrepancy*weight).sum(axes)/weight.sum(axes).clamp_min(1e-6)
        losses.append((per_scene*confidence).mean())
    return torch.stack(losses).mean()


def field_objective(decoded, target, *, tversky_fp, boundary_weight=0.0):
    loss = models.color.voxel_color_loss(decoded, target)
    if tversky_fp is not None:
        loss = loss + .5 * tversky_loss(decoded[..., 3], target[..., 3], tversky_fp)
    if boundary_weight:
        loss = loss + boundary_weight * opacity_gradient_loss(decoded[..., 3], target[..., 3])
    return loss


def image_voxel_loss(model, codes, target, *, tversky_fp=None, boundary_weight=0.0,
                     weight=1.0, multiview_weight=0.0, latent_noise=0.0, pre_view_weight=0.0, post_view_weight=0.0, multiview_foreground=0.0, symmetry_weight=0.0, orbit_weight=0.0, depth_weight=0.0, source=None):
    """Use true cached 64³ RGBA supervision through the frozen voxel decoder."""
    if latent_noise:
        codes = codes + latent_noise * torch.randn_like(codes)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        decoded=model.decode_image(codes, source) if source is not None else model.decode(codes)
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
    if symmetry_weight:
        loss = loss + symmetry_weight * symmetry_loss(prediction, alpha)
    if multiview_weight:
        views = ((0, 0), (90, 0), (0, 90))
        view_loss = []
        for yaw, pitch in views:
            rgb, mask = pipeline.render_field(decoded, yaw, pitch, side=24, steps=32, return_alpha=True)
            with torch.no_grad():
                reference, alpha_view = pipeline.render_field(target, yaw, pitch, side=24, steps=32, return_alpha=True)
            silhouette = F.binary_cross_entropy(mask.clamp(1e-6, 1-1e-6), alpha_view,
                                                weight=1+multiview_foreground*alpha_view)
            color = ((rgb-reference).abs() * (1 + 3*alpha_view[..., None])).mean()
            view_loss.append(silhouette + color)
        loss = loss + multiview_weight * torch.stack(view_loss).mean()
    if orbit_weight or depth_weight:
        cameras = tuple((yaw, 0) for yaw in range(0, 360, 45)) + ((0, 35), (90, -25), (180, 35), (270, -25))
        yaw, pitch = cameras[int(torch.randint(len(cameras), ()))]
        projected, silhouette = pipeline.render_field(decoded, yaw, pitch, side=32, steps=32, return_alpha=True)
        with torch.no_grad():
            reference, occupied = pipeline.render_field(target, yaw, pitch, side=32, steps=32, return_alpha=True)
        axes = (1,2)
        overlap = 1 - 2*(silhouette*occupied).sum(axes)/(silhouette+occupied).sum(axes).clamp_min(1e-6)
        mask_loss = F.binary_cross_entropy(silhouette.clamp(1e-6,1-1e-6), occupied, weight=1+3*occupied)
        color = ((projected-reference).abs()*(1+3*occupied[...,None])).mean()
        loss = loss + orbit_weight*(overlap.mean()+.25*mask_loss+.15*color)
        if depth_weight:
            depth,_=projected_depth(decoded,yaw,pitch)
            with torch.no_grad():
                target_depth,target_opacity=projected_depth(target,yaw,pitch)
            depth_error=((depth-target_depth).abs()*target_opacity).sum()/target_opacity.sum().clamp_min(1e-6)
            loss = loss + depth_weight*depth_error
    if pre_view_weight or post_view_weight:
        feedback = next((layer for layer in model.image_encoder[0]
                         if isinstance(layer, daytime_variants.MultiviewFeedback)),None)
        count = feedback.view_channels//4 if pre_view_weight else 3
        references = []
        with torch.no_grad():
            for yaw, pitch in daytime_variants.VIEW_CAMERAS[:count]:
                references.append(pipeline.render_field(target, yaw, pitch, side=16, steps=32, return_alpha=True))
        def view_map_loss(generated):
            views = []
            for index, (reference, alpha_view) in enumerate(references[:generated.shape[1]]):
                predicted = generated[:, index].movedim(1, -1)
                silhouette = F.binary_cross_entropy(predicted[..., 3].clamp(1e-6, 1-1e-6), alpha_view)
                color = ((predicted[..., :3]-reference).abs() * (1 + 3*alpha_view[..., None])).mean()
                views.append(silhouette + color)
            return torch.stack(views).mean()
        if pre_view_weight:
            generated = feedback.views[:len(target)].reshape(len(target), count, 4, 16, 16)
            loss = loss + pre_view_weight * view_map_loss(generated)
        if post_view_weight:
            loss = loss + post_view_weight * view_map_loss(model.latent_view_feedback.views)
    return weight * loss


def image_render_loss(model, codes, source, step, *, weight=1.0, feedback_source=None):
    loss = models.image_render_loss(model, codes, source, step, feedback_source=feedback_source)
    return None if loss is None else weight * loss


def train(number, *, dim, source, variant=None, rate=.00055, field_steps=11639,image_steps=30000,
          image_target_interval=8, image_target_batch=2, image_tversky_fp=None, field_tversky_fp=None,
          image_translation_radius=None, image_latent_weight=None, field_image_code_mix=None,
          image_target_sampling=None, field_boundary_weight=None, field_encoder_frozen=None,
          image_boundary_weight=None, image_voxel_weight=None, image_render_weight=None,
          image_multiview_weight=None, image_latent_noise=None, image_pre_view_weight=None, image_post_view_weight=None, image_denoiser_only=False, image_multiview_foreground=None, image_symmetry_weight=None, image_background_noise_probability=None, image_background_noise_strength=None, image_orbit_weight=None, image_background_noise_diverse=None, image_depth_weight=None):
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
    if image_pre_view_weight is None:
        image_pre_view_weight = architecture.get('image_pre_view_weight', 0.0)
    if image_background_noise_probability is None:
        image_background_noise_probability = architecture.get('image_background_noise_probability', 0.0)
    if image_background_noise_diverse is None:
        image_background_noise_diverse = architecture.get('image_background_noise_diverse', False)
    if image_background_noise_strength is None:
        image_background_noise_strength = architecture.get('image_background_noise_strength', .1)
    if not 0 <= image_background_noise_probability <= 1 or image_background_noise_strength < 0:
        raise ValueError('Background noise probability and strength must be nonnegative; probability at most one')
    if image_depth_weight is None:
        image_depth_weight = architecture.get('image_depth_weight', 0.0)
    if image_orbit_weight is None:
        image_orbit_weight = architecture.get('image_orbit_weight', 0.0)
    if image_symmetry_weight is None:
        image_symmetry_weight = architecture.get('image_symmetry_weight', 0.0)
    if image_multiview_foreground is None:
        image_multiview_foreground = architecture.get('image_multiview_foreground', 0.0)
    if image_post_view_weight is None:
        image_post_view_weight = architecture.get('image_post_view_weight', 0.0)
    if image_post_view_weight and '_latentviews' not in variant:
        raise ValueError('Post-latent view supervision requires the latent-view architecture')
    if image_pre_view_weight and not any(suffix in variant for suffix in ('_viewfeedback', '_globalviewfeedback')):
        raise ValueError('Pre-latent view supervision requires the view-feedback architecture')
    if min(image_multiview_weight, image_latent_noise, image_pre_view_weight, image_post_view_weight, image_multiview_foreground, image_symmetry_weight, image_orbit_weight, image_depth_weight) < 0:
        raise ValueError('Multiview weight and latent noise must be nonnegative')
    if image_denoiser_only and ('_denoise' not in variant or field_steps != 0):
        raise ValueError('Denoiser-only training requires a learned denoiser and frozen voxel stage')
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
    extensions = ('_imageconv', '_latentmix', '_viewfeedback', '_denoise', '_sourcefeedback',
                  '_latentviews', '_spatialdenoise', '_globalviewfeedback', '_sourcewide', '_sourceresidual', '_sixviews', '_previewvoxel')
    assert variant == parent_variant or (parent_variant is not None and
                                         any(variant == parent_variant + suffix for suffix in extensions))
    pipeline.main(
        number=number,dim=dim,model_factory=partial(initialize,source=source,variant=variant),
        encoder_kind='overnight_spatial',host_cache=True,
        extra_field_loss=(models.color.voxel_color_loss if field_tversky_fp is None and not field_boundary_weight else
                          partial(field_objective, tversky_fp=field_tversky_fp, boundary_weight=field_boundary_weight)),
        extra_image_loss=(partial(image_render_loss, weight=image_render_weight) if image_render_weight else None),
        extra_image_target_loss=partial(image_voxel_loss, tversky_fp=image_tversky_fp,
                                        boundary_weight=image_boundary_weight, weight=image_voxel_weight,
                                        multiview_weight=image_multiview_weight, latent_noise=image_latent_noise,
                                        pre_view_weight=image_pre_view_weight, post_view_weight=image_post_view_weight,
                                        multiview_foreground=image_multiview_foreground, symmetry_weight=image_symmetry_weight,
                                        orbit_weight=image_orbit_weight, depth_weight=image_depth_weight),
        image_target_interval=image_target_interval,
        image_target_batch=image_target_batch,
        image_translation_radius=image_translation_radius,image_latent_weight=image_latent_weight,
        field_image_code_mix=field_image_code_mix,
        image_target_sampling=image_target_sampling,
        field_encoder_frozen=field_encoder_frozen, image_denoiser_only=image_denoiser_only,
        image_background_noise_probability=image_background_noise_probability,
        image_background_noise_strength=image_background_noise_strength,
        image_background_noise_diverse=image_background_noise_diverse,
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
                          image_latent_noise=image_latent_noise, image_pre_view_weight=image_pre_view_weight, image_post_view_weight=image_post_view_weight, image_denoiser_only=image_denoiser_only,
                          image_multiview_foreground=image_multiview_foreground, image_symmetry_weight=image_symmetry_weight,
                          image_background_noise_probability=image_background_noise_probability,
                          image_background_noise_strength=image_background_noise_strength, image_orbit_weight=image_orbit_weight,
                          image_background_noise_diverse=image_background_noise_diverse, image_depth_weight=image_depth_weight)),
    )
