"""Stage 1 learns a shared latent decoder; stage 2 reuses it with twelve views."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from compact_latent import CompactLatent, EXPERIMENT, GENERATOR_FLAGS, GLOBAL_SIZE, generator_from_checkpoint, offset_cameras
from novel_view import BASELINE, OUT, SEED, VIEWS, TargetRows, arrays, pipeline, view_loss, write_json, append
from novel_view_spatial import loss, models
from rolling_orbit import CAMERAS


def save(model, history, stage, steps, path):
    pending = path.with_suffix('.pending')
    torch.save(dict(state=model.state_dict(), with_views=stage >= 2,
                    stage=stage, steps=steps, history=history, spatial_detail=model.spatial_detail, source_detail=model.source_detail, view_latent_detail=model.view_latent_detail, latent_channels=model.latent_channels, latent_patch=model.latent_patch,
                    view_count=model.view_count, view_layout=model.view_layout, gated_views=model.gated_views, query_views=model.query_views,
                    generator_config={key:getattr(model.generator,key) for key in GENERATOR_FLAGS}), pending)
    pending.replace(path)


def source_batch(source, views, indices, extra, noise_rng, primary=None, color_order=None):
    if primary is None:
        images = torch.from_numpy(source[indices]).cuda().float()/255
        cameras = [pipeline.ISO]
    else:
        images = torch.from_numpy(views[indices, primary, ..., :3]).cuda().float()/255
        cameras = [VIEWS[primary]]
    images = images[:, None]
    if len(extra):
        additional = torch.from_numpy(views[indices[:, None], extra[None, :], ..., :3]).cuda().float()/255
        images = torch.cat((images, additional), 1)
        cameras += [VIEWS[int(index)] for index in extra]
    bg = images.new_tensor(pipeline.BACKGROUND)
    matte = (pipeline.quantize(images) == pipeline.quantize(bg)).all(-1, keepdim=True)
    clean = torch.where(matte, bg, images)
    if color_order is not None:
        clean = torch.where(matte, bg, clean[..., color_order])
    augmented = pipeline.noisy_background(clean.flatten(0, 1), bg, pipeline.quantize(bg), .5, .1, noise_rng, diverse=True).unflatten(0, clean.shape[:2])
    return clean, augmented, cameras


def reference_view(views, indices, camera_index, color_order):
    reference = torch.from_numpy(views[indices, camera_index]).cuda().float()/255
    if color_order is not None:
        # Cached targets are composited over the fixed background. Permute their
        # foreground chroma while retaining the blending contribution of the matte.
        rgb, alpha = reference[..., :3], reference[..., 3:]
        background = rgb.new_tensor(pipeline.BACKGROUND)
        rgb = (rgb[..., color_order] + (background-background[color_order])*(1-alpha)).clamp(0,1)
        reference = torch.cat((rgb, alpha), -1)
    return reference


def supervised_view_loss(model, latent, views, indices, rng, color_order, stage, train_view_head, contour_weight):
    camera_indices = rng.choice(len(VIEWS), 2, replace=False) if train_view_head else [int(rng.integers(len(VIEWS)))]
    references = torch.stack([reference_view(views, indices, int(index), color_order) for index in camera_indices], 1).flatten(0,1)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        generated = model.novel_views(latent, [VIEWS[int(index)] for index in camera_indices]).flatten(0,1)
    objective = view_loss(generated, references, detail=.4 if train_view_head else .2, overlap=.5 if train_view_head else .3)
    if contour_weight:
        alpha=references[...,3].unsqueeze(1)
        band=(F.max_pool2d(alpha,3,1,1)+F.max_pool2d(-alpha,3,1,1)).squeeze(1)
        error=(generated.float()-references).abs()
        contour=(error[...,3]+.5*error[...,:3].mean(-1))*band
        objective=objective+contour_weight*contour.sum()/band.sum().clamp_min(1)
    if stage>=6:
        residual=generated[..., :3]-references[..., :3]
        mask=references[..., 3]
        objective=objective+(.5 if train_view_head else .35)*models.color.weighted_error(residual,mask)+(.25 if train_view_head else .15)*models.color.color_detail(residual,mask)
    return objective


@torch.no_grad()
def initialize_bottleneck(model, targets, source, views, ids, noise_rng, seed, previous_codec=None):
    """Fit a spatial basis to image, multi-image and voxel training codes."""
    patch = model.latent_patch
    width = 16*patch**3
    bottleneck_width = model.latent_shape[0]
    total = torch.zeros(width, device='cuda', dtype=torch.float64)
    gram = torch.zeros(width, width, device='cuda', dtype=torch.float64)
    count = 0
    if previous_codec is not None:
        target_total = torch.zeros_like(total)
        target_gram = torch.zeros_like(gram)
        cross = torch.zeros_like(gram)

    def vectors(world):
        grid = world.unfold(2,patch,patch).unfold(3,patch,patch).unfold(4,patch,patch)
        return grid.permute(0,2,3,4,1,5,6,7).reshape(-1,width).double()

    def accumulate(_module, inputs):
        nonlocal count
        world = inputs[0]
        points = vectors(world)
        total.add_(points.sum(0))
        gram.add_(points.T @ points)
        count += len(points)
        if previous_codec is not None:
            compression, compress_bias, expansion, expand_bias = previous_codec
            previous_patch = compression.shape[-1]
            encoded = F.conv3d(world,compression,compress_bias,stride=previous_patch)
            if previous_patch == 1:
                restored = F.conv3d(encoded,expansion,expand_bias)
            else:
                restored = F.conv_transpose3d(encoded,expansion,expand_bias,stride=previous_patch)
            outputs = vectors(restored)
            target_total.add_(outputs.sum(0))
            target_gram.add_(outputs.T @ outputs)
            cross.add_(points.T @ outputs)

    rng = np.random.default_rng(seed)
    indices = rng.choice(ids, min(96, len(ids)), replace=False)
    with model.latent_compress.register_forward_pre_hook(accumulate):
        for batch in np.array_split(indices, (len(indices) + 2) // 3):
            field = torch.stack([targets.row(int(index)) for index in batch])
            model.encode(field)
            model.image_code(source_batch(source, views, batch, (), noise_rng)[0][:, 0])
            extra = rng.choice(len(VIEWS), 2, replace=False)
            images, _, cameras = source_batch(source, views, batch, extra, noise_rng)
            model.encode_images(images, cameras)

    input_mean = total / count
    input_cov = gram/count - torch.outer(input_mean,input_mean)
    target_mean = input_mean if previous_codec is None else target_total/count
    target_cov = input_cov if previous_codec is None else target_gram/count - torch.outer(target_mean,target_mean)
    bias = target_mean.reshape(16,patch**3).mean(1)
    # The transposed convolution shares each output bias across patch positions.
    center = bias.repeat_interleave(patch**3)
    offset = target_mean - center
    moments = target_cov + torch.outer(offset,offset)
    values, basis = torch.linalg.eigh(moments)
    basis = basis[:, -bottleneck_width:].flip(1)
    predictor = basis
    if previous_codec is not None:
        # Regress the parent decoder's leading components from the original
        # encoder features so narrowing preserves its learned spatial transform.
        measured = cross/count - torch.outer(input_mean,target_mean)
        ridge = (input_cov.trace()/width*1e-8).clamp_min(1e-10)
        regularized = input_cov + torch.eye(width,device='cuda',dtype=torch.float64)*ridge
        predictor = torch.linalg.solve(regularized,measured @ basis)
    model.latent_compress.weight.copy_(predictor.T.reshape_as(model.latent_compress.weight))
    model.latent_compress.bias.copy_(offset @ basis - input_mean @ predictor)
    expansion = basis if patch == 1 else basis.T
    model.latent_expand.weight.copy_(expansion.reshape_as(model.latent_expand.weight))
    model.latent_expand.bias.copy_(bias)
    method = 'training-code PCA' if previous_codec is None else 'regression onto PCA of the parent decoder input'
    return dict(method=method,scenes=len(indices),patch_side=patch,
                retained_channel_variance=float(values[-bottleneck_width:].sum()/values.sum()))


def teacher_opacity_loss(prediction, target, teacher):
    predicted=prediction[...,3].float()
    reference=target[...,3].float()
    suggested=teacher[...,3].float()
    improve=(suggested-reference).abs() < .9*(predicted.detach()-reference).abs()
    near_surface=(reference>.05) | (suggested>.10)
    mask=improve & near_surface
    return ((predicted-suggested).abs()*mask).sum()/mask.sum().clamp_min(1)


def train(stage, steps, batch_size, rate, resume=False, start_from=None, field_only=False, train_view_head=False, deadline=None, latent_channels=None, view_count=None, view_layout=None, mixed_views=False, gated_views=False, distill_v3c=0., latent_patch=None, contour_weight=0., view_rate_factor=.15, seed=None, query_views=False, noncanonical_probability=.5, source_rate_factor=None, source_only=False):
    if deadline is not None and time.time()>=deadline:
        raise ValueError("Training deadline has already elapsed")
    if not 0 <= noncanonical_probability <= 1:
        raise ValueError('Noncanonical sampling probability must be between 0 and 1')
    EXPERIMENT.mkdir(exist_ok=True)
    seed=SEED+stage if seed is None else seed
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    source, views, _, ready = arrays(include_codes=False)
    ids = np.flatnonzero(ready)
    targets = TargetRows()
    parent = json.loads((BASELINE/'provenance.json').read_text())
    assert targets.digest == parent['dataset_sha256']
    path = EXPERIMENT / f'stage-{stage}.pt'
    history = []
    warm_start = None
    saved = None
    field_only = field_only or stage == 3
    if source_only and (field_only or train_view_head or stage<6):
        raise ValueError("Source-only refinement requires a posed-source checkpoint and frozen decoders")
    if stage >= 2 or resume:
        previous = path if resume else (start_from or EXPERIMENT/f'stage-{stage-1}.pt')
        warm_start = dict(path=str(previous), sha256=pipeline.training.digest(previous))
        saved = torch.load(previous, weights_only=True, mmap=True, map_location='cpu')
    if field_only and saved is not None:
        spatial_detail=saved.get('spatial_detail',False)
        source_detail=saved.get('source_detail',False)
        view_latent_detail=saved.get('view_latent_detail',False)
    else:
        spatial_detail=stage>=5
        source_detail=stage>=6
        view_latent_detail=stage>=7
    previous_width = saved.get('latent_channels', 16) if saved is not None else 16
    width = previous_width if latent_channels is None else latent_channels
    previous_patch = (saved or {}).get("latent_patch",1)
    patch = previous_patch if latent_patch is None else latent_patch
    new_bottleneck = (width,patch) != (previous_width,previous_patch)
    view_count = (saved or {}).get("view_count", 12) if view_count is None else view_count
    view_layout = (saved or {}).get("view_layout", "rings") if view_layout is None else view_layout
    gated_views = gated_views or (saved or {}).get("gated_views",False)
    query_views = query_views or (saved or {}).get("query_views",False)
    model = CompactLatent(generator_from_checkpoint(), spatial_detail=spatial_detail,
                          source_detail=source_detail, view_latent_detail=view_latent_detail,
                          latent_channels=width, view_count=view_count, view_layout=view_layout, gated_views=gated_views, latent_patch=patch,
                          query_views=query_views).cuda()
    model.generator.eval().requires_grad_(False)
    previous_codec = None
    if saved is not None:
        state = saved['state']
        if new_bottleneck and 'latent_compress.weight' in state:
            names=('latent_compress.weight','latent_compress.bias','latent_expand.weight','latent_expand.bias')
            previous_codec=tuple(state[name].to('cuda',dtype=torch.float32) for name in names)
            state={name:weight for name,weight in state.items() if name not in names}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or any(not key.startswith(('field_patch.', 'detail_decoder.', 'source_confidence.', 'source_residual.', 'view_latent_features.', 'latent_compress.', 'latent_expand.', 'view_gate.', 'view_features.query.')) for key in missing):
            raise ValueError(f'Incompatible continuation: {missing}, {unexpected}')
        if resume:
            history = saved['history']
        del saved,state
    if stage == 1:
        model.view_features.requires_grad_(False)
    elif stage == 2:
        for module in (model.source_weight, model.field_stem, model.field_global, model.field_world):
            module.requires_grad_(False)
    elif field_only:
        # Repair the voxel-input latent while keeping the complete source image
        # route and the shared reconstruction and view decoders bit-identical.
        model.requires_grad_(False)
        for module in (model.field_stem, model.field_global, model.field_world):
            module.requires_grad_(True)
        if model.spatial_detail:
            model.field_patch.requires_grad_(True)
    elif source_only:
        model.requires_grad_(False)
        model.source_weight.requires_grad_(True)
        if model.source_detail:
            model.source_confidence.requires_grad_(True)
            model.source_residual.requires_grad_(True)
    if stage >= 6 and not field_only:
        # Adapt the source encoder slowly while protecting the reused novel-view decoder.
        for module in (model.generator.encoder, model.generator.source_film, model.generator.world_lift):
            module.requires_grad_(True)
    if train_view_head and not field_only:
        # The shared latent is now established. Fine-tune only the camera-conditioned
        # view head at a low rate, with true held-view targets on both input routes.
        for module in (model.generator.condition, model.generator.camera_film, model.generator.world_project, model.generator.decoder):
            module.requires_grad_(True)
    source_prefixes=("encoder.", "source_film.", "world_lift.")
    source_parameters = [p for name,p in model.generator.named_parameters() if p.requires_grad and name.startswith(source_prefixes)]
    view_parameters = [p for name,p in model.generator.named_parameters() if p.requires_grad and not name.startswith(source_prefixes)]
    reconstruction_parameters = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith("generator.")]
    groups = [{"params": reconstruction_parameters, "lr": rate}]
    source_factor=(.05 if train_view_head else .15) if source_rate_factor is None else source_rate_factor
    source_rate=rate*source_factor
    if source_parameters:
        groups.append({"params": source_parameters, "lr": source_rate})
    if view_parameters:
        groups.append({"params": view_parameters, "lr": rate*view_rate_factor})
    optimizer = torch.optim.AdamW(groups, lr=rate, fused=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: .12 + .88 * (1 + math.cos(math.pi * step / steps)) / 2)
    rng = np.random.default_rng(seed)
    noise_rng = torch.Generator(device='cuda').manual_seed(seed+17)
    parameter_count = sum(p.numel() for p in model.parameters())
    if field_only and train_view_head:
        raise ValueError("Field-only refinement cannot train the view decoder")
    teacher = None
    teacher_record = None
    if distill_v3c:
        if field_only or stage < 6 or not 0 < distill_v3c <= 1:
            raise ValueError("V3c distillation requires joint training and a loss weight in (0, 1]")
        from novel_view_infer import load_accepted_pipeline

        teacher = load_accepted_pipeline()
        provenance = json.loads((BASELINE/'novel-view/provenance.json').read_text())
        teacher_record = dict(auxiliary=provenance['auxiliary'],weight=distill_v3c,
                              route='Canonical single-image steps only',
                              mask='Near-surface voxels where the teacher has lower opacity error')
    mode_probabilities=[.6,.15,.25] if train_view_head else [.8,.1,.1]
    generator_digest = pipeline.training.digest(OUT/'generator.pt')
    alternatives = ((4, "staggered"), (6, "orbit"), (6, "near"), (8, "staggered"), (12, "rings"), (18, "rings"))
    record = dict(stage=stage, candidate_views=view_count if stage >= 2 else 0, view_layout=view_layout,
                  mixed_view_training=alternatives if mixed_views else None, gated_views=model.gated_views, query_views=model.query_views,
                  v3c_distillation=teacher_record, contour_weight=contour_weight,
                  latent_values=model.latent_size, latent_channels=width, latent_shape=model.latent_shape,
                  latent_patch=patch, parameters=parameter_count,
                  fp16_weight_bytes=sum(p.numel()*2 for p in model.parameters()),
                  generator_checkpoint_sha256=generator_digest,
                  dataset_sha256=targets.digest, parent_checkpoint_sha256=parent['checkpoint_sha256'],
                  step_budget=steps, planned_steps=steps, training_deadline=deadline, training_seed=seed, image_sources={3:'voxel encoder only; image route frozen',4:'canonical or randomized primary RGB; two additional real posed views on every third image step',5:'canonical or randomized primary RGB; two additional real posed views on every third image step',6:'one, three or six posed RGB sources; randomized primary on half of image steps',7:'one, three or six posed RGB sources; randomized primary on half of image steps',8:'one, three or six posed RGB sources; randomized primary on half of image steps'}.get(stage, 'one canonical RGB plus two additional real posed views on every third image step'),
                  rate=rate, batch_size=batch_size, quality_accepted=False,
                  continuation={4:'Joint field/image training; strengthened occupied color loss, randomized primary camera, 50% field steps',5:'Zero-initialized local field patch encoder and learned subvoxel residual decoder; direct visible chromatic render supervision',6:'Pose-aware spatial source fusion, one to six observed images, low-rate source encoder tuning, consistent RGB permutations, image/field latent alignment and novel-view supervision',7:'Project twelve novel-view codes alongside generated images; train with image/code branch dropout and INT4/INT8 cache quantization',8:'Joint low-rate camera-conditioned view decoder refinement with two actual target views on each image and field step'}.get(stage),
                  spatial_detail=model.spatial_detail, source_detail=model.source_detail, view_latent_detail=model.view_latent_detail, warm_start=warm_start, field_only=field_only, source_only=source_only, train_view_head=train_view_head,
                  source_encoder_rate=source_rate if stage>=6 and not field_only else 0., noncanonical_probability=noncanonical_probability, color_permutation_probability=.3 if stage>=6 else 0., image_field_alignment=(.03,.07) if stage>=6 and not field_only else None, view_decoder_rate=rate*view_rate_factor if train_view_head else 0., target_views_per_step=2 if train_view_head else 1, view_cache_quantization_probability=.2 if model.view_latent_detail and not field_only else 0., view_branch_probabilities=dict(zip(("both","images","latents"),mode_probabilities)) if model.view_latent_detail and not field_only else None, observed_camera_orbit_probability=.6 if train_view_head else 0., view_detail_weight=.4 if train_view_head else .2, view_overlap_weight=.5 if train_view_head else .3)
    if source_only:
        record.update(continuation='Fine-tune the posed-image encoder and source fusion with both decoders, latent compression and voxel encoder frozen')
    elif field_only and stage!=3:
        record.update(continuation='Field-encoder repair with both decoders and entire observed-image route frozen',image_sources='voxel encoder only; image route frozen')
    elif train_view_head:
        record.update(continuation='Joint low-rate view decoder refinement with two actual novel-view targets and observed-camera render consistency',image_sources='one, three or six posed RGB sources; randomized primary on half of image steps')
    elif stage>=7:
        record.update(continuation=f'Project {view_count} novel-view codes alongside generated images; train with image/code branch dropout and INT4/INT8 cache quantization',image_sources='one, three or six posed RGB sources; randomized primary on half of image steps')
    if stage>=6 and not field_only:
        record['image_sources']=f'One, three or six posed RGB sources; randomized primary on {noncanonical_probability:.0%} of image steps'
    if new_bottleneck and hasattr(model,'latent_compress'):
        record['bottleneck_initialization'] = initialize_bottleneck(
            model, targets, source, views, ids,
            torch.Generator(device='cuda').manual_seed(SEED), SEED, previous_codec)
        record['continuation'] += f' with spatial latent shape {model.latent_shape}'
    elif width != 16:
        record['continuation'] += f' at fixed spatial latent shape {model.latent_shape}'
    if stage >= 10:
        record['continuation'] += f'; {view_count} default generated views in the {view_layout} layout'
        if mixed_views:
            record['continuation'] += '; train with several camera layouts and view counts'
        if model.gated_views:
            record['continuation'] += '; learn per-voxel RGB and projected-code weights'
        if model.query_views:
            record['continuation'] += '; condition per-view confidence on the shared voxel seed'
        if distill_v3c:
            record['continuation'] += '; distill the V3c single-image voxel route on training scenes'
        if contour_weight:
            record['continuation'] += '; supervise foreground contours in the generated views'
        if noncanonical_probability!=.5 or source_rate_factor is not None:
            record['continuation'] += f'. Randomize the primary observed camera on {noncanonical_probability:.0%} of image steps with source encoder learning rate {source_rate:.2g}'
    write_json(EXPERIMENT/f'stage-{stage}-recipe.json', record)
    print(f'Stage {stage}: {parameter_count:,} parameters; {record["fp16_weight_bytes"]/1e6:.1f} MB FP16 total; {model.latent_size:,} shared latent values.',flush=True)
    started = time.time()
    interval_losses = {'image': [], 'field': [], 'teacher': []}
    for step in range(1, steps+1):
        indices = rng.choice(ids, batch_size)
        target = torch.stack([targets.row(int(index)) for index in indices])
        field_step = field_only or (not source_only and step % (3 if stage >= 6 else (2 if stage >= 4 else 4)) == 0)
        extra = rng.choice(len(VIEWS), 2, replace=False) if step % 3 == 0 and not field_step else np.empty(0, dtype=np.int64)
        primary = int(rng.integers(len(VIEWS))) if stage >= 4 and not field_step and step % 5 == 1 else None
        if stage >= 6 and not field_step:
            primary = int(rng.integers(len(VIEWS))) if rng.random() < noncanonical_probability else None
            count = int(rng.choice([0, 0, 2, 5]))
            eligible = [i for i in range(len(VIEWS)) if i != primary]
            extra = rng.choice(eligible, count, replace=False)
        if primary is not None:
            extra = extra[extra != primary]
        color_order = rng.permutation(3).tolist() if stage>=6 and rng.random()<.3 else None
        if color_order is not None:
            target = torch.cat((target[..., :3][..., color_order], target[..., 3:]), -1)
        clean, source_images, source_cameras = source_batch(source, views, indices, extra, noise_rng, primary, color_order)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if field_step:
                latent = model.encode(target)
            else:
                latent = model.encode_images(source_images, source_cameras)
            mode = str(rng.choice(["both", "images", "latents"], p=mode_probabilities)) if model.view_latent_detail and not field_only else "both"
            view_bits=int(rng.choice([4,8])) if model.view_latent_detail and not field_only and mode!="images" and rng.random()<.2 else None
            cameras = None
            if mixed_views and rng.random() < .60:
                count, layout = alternatives[rng.integers(len(alternatives))]
                cameras = offset_cameras(source_cameras[0], count, layout)
            prediction = model.reconstruct(latent, with_views=stage >= 2, anchor=source_cameras[0],
                                           view_mode=mode, view_bits=view_bits, cameras=cameras)
        # Give observed-camera render consistency a dedicated share of image steps.
        # Keep the same full-orbit objective on all other steps.
        orbit_cameras=source_cameras if train_view_head and not field_step and rng.random()<.6 else CAMERAS
        voxel_loss = loss(prediction, target, orbit=True, orbit_weight=.3, orbit_cameras=orbit_cameras,
                          visible_color_weight=.8 if stage>=5 else 0., visible_detail_weight=.3 if stage>=5 else 0.)
        objective = voxel_loss
        if stage >= 4:
            residual = prediction[..., :3] - target[..., :3]
            color_weight = .35 if stage >= 5 else .75
            objective = objective + color_weight * models.color.weighted_error(residual, target[..., 3]) + .35 * models.color.color_detail(residual, target[..., 3])
        latent_loss = target.new_zeros(())
        image_loss = target.new_zeros(())
        if field_step and (stage in (1,3) or stage >= 4):
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                image_latent = model.image_code(clean[:, 0])
            global_weight, spatial_weight = (.3,.6) if stage==1 else (.05,.1)
            latent_loss = global_weight * F.smooth_l1_loss(latent[:, :GLOBAL_SIZE], image_latent[:, :GLOBAL_SIZE]) + spatial_weight * F.smooth_l1_loss(latent[:, GLOBAL_SIZE:], image_latent[:, GLOBAL_SIZE:])
            image_loss = supervised_view_loss(model,latent,views,indices,rng,color_order,stage,train_view_head,contour_weight)
            objective = objective + latent_loss + (.5 if stage==1 else (.45 if train_view_head else .3))*image_loss
        if stage >= 6 and not field_step:
            image_loss = supervised_view_loss(model,latent,views,indices,rng,color_order,stage,train_view_head,contour_weight)
            # Anchor observed-image codes to the world-aligned field representation.
            # Use detached targets so the reconstruction route remains independently supervised.
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                target_latent = model.encode(target)
            latent_loss=.03*F.smooth_l1_loss(latent[:, :GLOBAL_SIZE],target_latent[:, :GLOBAL_SIZE])+.07*F.smooth_l1_loss(latent[:, GLOBAL_SIZE:],target_latent[:, GLOBAL_SIZE:])
            objective = objective + (.65 if train_view_head else .5) * image_loss + latent_loss

        if teacher is not None and primary is None and not len(extra) and not field_step:
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                teacher_field=teacher.image_field(clean[:,0])
            transfer=teacher_opacity_loss(prediction,target,teacher_field)
            objective=objective+distill_v3c*transfer
            interval_losses['teacher'].append(float(transfer.detach()))
        objective.backward()
        optimizer.step()
        schedule.step()
        interval_losses['field' if field_step else 'image'].append(float(voxel_loss.detach()))
        deadline_reached=deadline is not None and time.time()>=deadline
        finished=step==steps or deadline_reached
        if step % 100 == 0 or step == 1 or finished:
            value = dict(step=step, loss=float(objective.detach()), voxel=float(voxel_loss.detach()),
                         latent=float(latent_loss.detach()), view=float(image_loss.detach()),
                         image_voxel_loss=float(np.mean(interval_losses['image'])) if interval_losses['image'] else None,
                         field_voxel_loss=float(np.mean(interval_losses['field'])) if interval_losses['field'] else None,
                         elapsed_seconds=time.time()-started)
            if interval_losses['teacher']:
                value['v3c_transfer_loss']=float(np.mean(interval_losses['teacher']))
            interval_losses = {'image': [], 'field': [], 'teacher': []}
            history.append(value)
            print(value,flush=True)
        if finished:
            record.update(step_budget=step,stopped_at_deadline=deadline_reached,final_learning_rate=optimizer.param_groups[0]["lr"])
        if step % 500 == 0 or finished:
            save(model, history, stage, step, path)
            if finished: write_json(EXPERIMENT/f'stage-{stage}-recipe.json',record)
            write_json(EXPERIMENT/f'stage-{stage}-training.json',dict(record,history=history,steps_completed=step))
        if finished: break
    append(dict(event='diagnostic', description=f'Compact shared latent, stage {stage}',
                status=f'{step} steps complete; {parameter_count:,} parameters; {record["fp16_weight_bytes"]/1e6:.1f} MB FP16 weights',
                checkpoint_sha256=pipeline.training.digest(path), evidence=record))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',type=int,choices=range(1,31))
    parser.add_argument('--steps',type=int,default=3000)
    parser.add_argument('--batch-size',type=int,default=3)
    parser.add_argument('--rate',type=float,default=.0005)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--start-from',type=Path)
    parser.add_argument('--field-only',action='store_true',help='Freeze both decoders and the observed-image route; repair the field encoder')
    parser.add_argument('--source-only',action='store_true',help='Freeze the voxel-input route and both decoders; repair posed image encoding')
    parser.add_argument('--view-head',action='store_true',help='Fine-tune the camera-conditioned novel-view head at a low learning rate')
    parser.add_argument('--latent-channels',type=int,choices=range(1,17))
    parser.add_argument('--latent-patch',type=int,choices=(1,2,4))
    parser.add_argument('--view-count',type=int,choices=range(1,33))
    parser.add_argument('--view-layout',choices=('rings','staggered','orbit','near'))
    parser.add_argument('--mixed-views',action='store_true',help='Train the same fusion decoder on several camera sets')
    parser.add_argument('--gated-views',action='store_true',help='Learn per-voxel gates for RGB and code residuals')
    parser.add_argument('--distill-v3c',type=float,default=0.,help='Weight of the frozen V3c opacity teacher on canonical single images')
    parser.add_argument('--contour-weight',type=float,default=0.,help='Extra supervision on novel-view silhouette boundaries')
    parser.add_argument('--view-rate-factor',type=float,default=.15,help='View generator learning rate relative to the voxel decoder')
    parser.add_argument('--seed',type=int,help='Match data and augmentation sampling across ablations')
    parser.add_argument('--query-views',action='store_true',help='Condition candidate-view pooling on the shared voxel seed')
    parser.add_argument('--noncanonical-probability',type=float,default=.5,help='Probability of using a randomized primary source pose')
    parser.add_argument('--source-rate-factor',type=float,help='Source encoder learning rate relative to the voxel decoder')
    parser.add_argument('--deadline',type=float,help='Unix timestamp for a graceful checkpoint and stop')
    args=parser.parse_args()
    torch.set_num_threads(2)
    train(args.stage,args.steps,args.batch_size,args.rate,args.resume,args.start_from,args.field_only,args.view_head,args.deadline,args.latent_channels,args.view_count,args.view_layout,args.mixed_views,args.gated_views,args.distill_v3c,args.latent_patch,args.contour_weight,args.view_rate_factor,args.seed,args.query_views,args.noncanonical_probability,args.source_rate_factor,args.source_only)
