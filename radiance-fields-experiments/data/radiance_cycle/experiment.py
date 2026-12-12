"""Training, periodic intermediate artifacts, and honest representation diagnostics."""
from dataclasses import asdict, replace
from enum import Enum
from pathlib import Path
import json
import math
import time
import torch
from torch.nn import functional as F
from .backgrounds import RECIPE as BACKGROUND_RECIPE, training_images
from .core import (Config, Cycle, DirectField, STAGES, field_loss, render_field,
                   save_modules, ISO, BACKGROUND)
from .deformation import coordinate_grid, deformation_targets
from .framing import framed_training_images
from .image_pose import MATCHED_TARGETS, RECIPE as POSE_RECIPE, posed_training_images, rotate_fields, sample_poses
from .multiview_corruption import corrupt_atlases
from .orbit_sources import orbit_batch, training_orbit
from .source_degradation import degrade_sources
from .silhouette import sampled_silhouette_loss


class CheckpointPolicy(Enum):
    REPORTS = "reports"
    PHASE_ENDS = "phase_ends"
    TRAINING_ONLY = "training_only"


def psnr(a,b):
    return float(-10*torch.log10(F.mse_loss(a,b).clamp_min(1e-12)))


def targets(data):
    return (data['text'],data['image'],data['multiview'],data['field'],data['image'],data['text'])


def cycle_losses(model, data, teacher=False, text_input=None, image_input=None, image_targets=None,
                 multiview_corruption=None, predicted_field_rows=None, retrieval_input=None, field_block_size=None):
    values = targets(data)
    if text_input is None:
        text_input = values[0]
    direct = model.config.image_field == 'direct'
    if teacher:
        if image_targets is not None:
            values = (*values[:2], *image_targets, values[-1])
        image_input = values[1] if image_input is None else image_input
        outputs = dict(text_to_image=model.stages['text_to_image'](text_input),
                       field_to_image=model.stages['field_to_image'](values[3]),
                       image_to_text=model.stages['image_to_text'](image_input if retrieval_input is None else retrieval_input))
        if direct:
            outputs[model.field_key] = model.infer_field(image_input)
        else:
            atlas = values[2] if multiview_corruption is None else corrupt_atlases(values[2], multiview_corruption)
            predicted_atlas = model.stage('image_to_multiview', image_input)
            if predicted_field_rows is not None:
                atlas = torch.where(predicted_field_rows[:, None, None, None], predicted_atlas, atlas)
            outputs['image_to_multiview'] = predicted_atlas
            outputs[model.field_key] = model.stage(model.field_key, atlas, source=image_input)
    else:
        outputs = model(text_input)
    stages = ('text_to_image', None, model.field_key, 'field_to_image', 'image_to_text') if direct else STAGES
    losses = {name:field_loss(outputs[name],values[i+1],block_size=field_block_size) if i==2 else F.mse_loss(outputs[name],values[i+1])
              for i,name in enumerate(stages) if name is not None}
    # Explicit reconstruction of the first *predicted* image, in addition to
    # supervising both images against the isometric mesh view.
    if not teacher:
        losses['image_cycle'] = F.mse_loss(outputs['field_to_image'],outputs['text_to_image'])
    return losses,outputs


def train_cycle(data, config, directory, teacher_steps=300, joint_steps=700, report_every=100, lr=0.002, device='cpu', seed=731566, deadline=None, checkpoint_policy=CheckpointPolicy.REPORTS, text_dropout=0.0):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    data = {k:v.to(device) if torch.is_tensor(v) else v for k,v in data.items()}
    torch.manual_seed(seed)
    model = Cycle(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=lr)
    return _fit_cycle(model, data, directory, optimizer, [],
                      (('independent', teacher_steps), ('joint', joint_steps)), report_every, lr, deadline, checkpoint_policy, text_dropout)


def continue_joint(data, config, checkpoint, directory, steps=1400, report_every=250, device='cpu', deadline=None, checkpoint_policy=CheckpointPolicy.REPORTS, text_dropout=0.0, resume=False, *, learning_rate=None, launch_deadline=None, strip_denoisers=False, batch_size=None, decoder_only=False):
    """Continue a completed joint fit, optionally enlarging its field stage or grid.

    Writes only to a separate directory; step numbers in post_joint are additional
    steps, while history retains the original independent/joint measurements.
    Enlarging a field stage or grid restarts Adam moments for the resized parameters.
    """
    checkpoint, directory = Path(checkpoint).resolve(), Path(directory).resolve()
    if directory == checkpoint or directory in checkpoint.parents or checkpoint.parent in directory.parents:
        raise ValueError('Continuation output must be separate from the source checkpoint tree')
    if steps < 1 or report_every < 1:
        raise ValueError('Continuation steps and reporting interval must be positive')
    if learning_rate is not None and (not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError('Continuation learning rate must be finite and positive')
    partial = directory / 'time-limit.pt'
    start_step = 0
    if resume and partial.is_file():
        source = json.loads((directory / 'source.json').read_text())
        if (Path(source['checkpoint']).resolve() != checkpoint or source['additional_steps'] != steps
                or source.get('batch_size') != batch_size
                or source.get('decoder_only', False) != decoder_only
                or (learning_rate is not None and any(rate != learning_rate for rate in source['learning_rates']))):
            raise ValueError('The interrupted continuation has a different source or step target')
        saved = torch.load(partial, map_location=device, weights_only=True)
        start_step = saved['step']
        if saved.get('status') != 'time_limit' or saved['phase'] != 'post_joint' or not 0 <= start_step < steps:
            raise ValueError('The interrupted continuation has an invalid checkpoint')
        print(f'Resuming post-joint training at step {start_step + 1} of {steps}.', flush=True)
    else:
        saved = torch.load(checkpoint / 'training.pt', map_location=device, weights_only=True)
    source_config = Config.from_dict(saved['config'])
    if saved['phase'] not in ('joint', 'post_joint'):
        raise ValueError('Post-joint training requires a joint or post-joint checkpoint')
    model = Cycle(config).to(device)
    decoder_prefix = 'stages.multiview_to_field.decoder_attention.'
    if decoder_only:
        if not config.decoder_attention_width:
            raise ValueError('Decoder-only training needs a decoder attention branch')
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith(decoder_prefix))
    optimizer = torch.optim.Adam(parameter for parameter in model.parameters() if parameter.requires_grad)
    adding_decoder = (not source_config.decoder_attention_width and config.decoder_attention_width
                      and config == replace(source_config, decoder_attention_width=config.decoder_attention_width))
    if source_config == config:
        model.load_state_dict(saved['state'])
        optimizer.load_state_dict(saved['optimizer'])
    elif adding_decoder:
        missing, unexpected = model.load_state_dict(saved['state'], strict=False)
        expected = {name for name in model.state_dict() if name.startswith(decoder_prefix)}
        if set(missing) != expected or unexpected:
            raise ValueError((missing, unexpected))
    elif strip_denoisers:
        if config != replace(source_config, denoiser_width=0):
            raise ValueError('Discarding denoisers must preserve the rest of the source architecture')
        model.load_state_dict({key: tensor for key, tensor in saved['state'].items() if key.startswith('stages.')})
    else:
        parent = Cycle(source_config).to(device)
        parent.load_state_dict(saved['state'])
        if source_config.field_side != config.field_side:
            model.load_finer_field(parent)
            reset_moments = ('stages.multiview_to_field.output.', 'stages.field_to_image.input.')
        else:
            model.load_widened_field(parent)
            reset_moments = ('stages.multiview_to_field.',)
        optimizer.load_state_dict(saved['optimizer'])
        for name, parameter in model.named_parameters():
            if name.startswith(reset_moments):
                optimizer.state.pop(parameter, None)
        del parent
    if learning_rate is not None:
        for group in optimizer.param_groups:
            group['lr'] = learning_rate
    data = {k:v.to(device) if torch.is_tensor(v) else v for k,v in data.items()}
    started = time.time()
    if launch_deadline is not None and started >= launch_deadline:
        raise TimeoutError('The experiment launch window has closed')
    directory.mkdir(parents=True, exist_ok=True)
    if not (resume and partial.is_file()):
        metadata = dict(optimizer_restarted=True) if strip_denoisers or adding_decoder else {}
        if decoder_only:
            metadata['decoder_only'] = True
        (directory / 'source.json').write_text(json.dumps(dict(checkpoint=str(checkpoint),
            source_phase=saved['phase'], source_step=saved['step'], additional_steps=steps,
            started_at_epoch=started, device=str(device),
            learning_rates=[group['lr'] for group in optimizer.param_groups], batch_size=batch_size, **metadata), indent=2))
    if start_step and 'cpu_rng' in saved:
        torch.set_rng_state(saved['cpu_rng'].cpu())
        if device == 'cuda' and saved.get('cuda_rng') is not None:
            torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
    history = list(saved['history'])
    del saved
    return _fit_cycle(model, data, directory, optimizer, history,
                      (('post_joint', steps),), report_every, deadline=deadline,
                      checkpoint_policy=checkpoint_policy, text_dropout=text_dropout, start_step=start_step, batch_size=batch_size)


def _save_partial(model, optimizer, directory, phase, step, history):
    device = next(model.parameters()).device
    staged = directory / 'time-limit.tmp.pt'
    torch.save(dict(config=asdict(model.config), state=model.state_dict(),
        optimizer=optimizer.state_dict(), phase=phase, step=step, history=history,
        status='time_limit', cpu_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None), staged)
    staged.replace(directory / 'time-limit.pt')


def training_image_batch(data, step, xyz, *, aligned=False):
    background_recipe = data.get('background_recipe', BACKGROUND_RECIPE)
    framing_every = data['framing_recipe']['every_steps'] if 'framing_recipe' in data and not aligned else None
    source_recipe = data.get('source_degradation')
    orbit_recipe = data.get('orbit_sources')
    image_input = None
    image_targets = None
    source_alpha = None
    orbit_index, mesh_step = orbit_batch(step, framing_every, orbit_recipe)
    orbit_step = orbit_index is not None
    if orbit_step:
        camera = (orbit_index - 1) % len(orbit_recipe['camera_offsets'])
        image_input, source_alpha, image_targets = training_orbit(data, step, camera)
    elif framing_every and mesh_step % framing_every == 0:
        framed = framed_training_images(data, mesh_step, return_alpha=source_recipe is not None)
        if source_recipe is not None:
            image_input, source_alpha = framed
        else:
            image_input = framed
    elif xyz is not None:
        deformed = deformation_targets(data, step, xyz, return_alpha=source_recipe is not None, shift_source=not aligned)
        image_input, image_targets = deformed[:2]
        if source_recipe is not None:
            source_alpha = deformed[2]
    elif 'pose_target_atlases' in data:
        image_input, pose_image, indices = sample_poses(
            data['image'], data['source_pose_bank'], step,
            canonical_probability=MATCHED_TARGETS['canonical_probability'],
            max_shift_fraction=data.get('pose_shift_fraction', POSE_RECIPE['max_shift_fraction']),
            background_recipe=background_recipe)
        rows = torch.arange(len(indices), device=indices.device)
        rotations = data['pose_target_transforms'][rows, indices]
        pose_fields = torch.empty_like(data['field'])
        for block in rows.split(8):
            pose_fields[block] = rotate_fields(data['field'][block], rotations[block])
        image_targets = (data['pose_target_atlases'][rows, indices], pose_fields, pose_image)
    elif 'source_pose_bank' in data:
        image_input = posed_training_images(data['image'], data['source_pose_bank'], step,
                                            background_recipe=background_recipe)
    elif 'source_transmittance' in data:
        image_input = training_images(data['image'], data['source_transmittance'], step,
                                      recipe=background_recipe)
        if source_recipe is not None:
            source_alpha = 1 - data['source_transmittance']
    return image_input, source_alpha, image_targets, orbit_step


def subset_training_entries(data, rows):
    """Slice entry-indexed inputs while retaining the full pool of overlay donors."""
    batch = dict(data)
    for key in ('text', 'image', 'multiview', 'field', 'heldout', 'deformation_pose_transforms',
                'deformation_object_heights', 'source_transmittance', 'source_pose_bank',
                'pose_target_atlases', 'pose_target_transforms', 'source_overlay_weights'):
        if key in batch:
            batch[key] = batch[key].index_select(0, rows)
    if 'text_variants' in batch:
        batch['text_variants'] = batch['text_variants'].index_select(1, rows)
    if 'orbit_source_bank' in batch:
        batch['orbit_source_bank'] = batch['orbit_source_bank'].index_select(2, rows)
    if 'stream_rows' in batch:
        batch.update(batch['stream_rows'](rows))
    return batch


def growth_batch_rows(count, new_start, batch_size, orbit_step, device):
    """Use real mesh sources for new objects, and old objects for recycled sources."""
    if not 0 < new_start < count or batch_size < 2:
        raise ValueError('Growth sampling requires old and new entries and a batch of at least two')
    old = torch.randperm(new_start, device=device)
    if orbit_step:
        return old[:batch_size]
    new = torch.randperm(count - new_start, device=device) + new_start
    new_count = min((batch_size + 1) // 2, len(new))
    old_count = min(batch_size - new_count, len(old))
    return torch.cat((new[:new_count], old[:old_count]))


def _fit_cycle(model, data, directory, optimizer, history, phases, report_every, lr=None, deadline=None, checkpoint_policy=CheckpointPolicy.REPORTS, text_dropout=0.0, start_step=0, batch_size=None):
    if not isinstance(checkpoint_policy,CheckpointPolicy):
        raise ValueError("Use an explicit CheckpointPolicy")
    config = model.config
    variants = data.get('text_variants')
    if variants is not None and (variants.ndim != 3 or variants.shape[1:] != data['text'].shape or not len(variants)):
        raise ValueError('Expected text variants shaped [variants, objects, embedding dimensions]')
    if not 0 <= text_dropout < 1:
        raise ValueError('Text dropout must be in [0, 1)')
    high_resolution = config.field_side >= 64
    if batch_size is not None and batch_size < 1:
        raise ValueError('Batch size must be positive')
    full_data = data
    streamed = 'stream_rows' in data
    if streamed and batch_size is None:
        raise ValueError('Streamed training requires a batch size')
    epoch_steps = math.ceil(len(data['text']) / batch_size) if streamed else 0
    xyz = coordinate_grid(data['field']) if 'deformation_pose_transforms' in data else None
    source_recipe = data.get('source_degradation')
    orbit_recipe = data.get('orbit_sources')
    field_block_size = 8 if high_resolution and (streamed or orbit_recipe and 'training_percent' in orbit_recipe) else None
    silhouette_recipe = data.get('silhouette_training')
    for phase,steps in phases:
        order = None
        if phase=='joint':
            # Generated intermediates initially differ from teacher inputs.
            # Restart Adam gently to protect pretrained downstream decoders.
            optimizer = torch.optim.Adam(model.parameters(),lr=lr*0.1)
        for step in range(start_step + 1, steps + 1):
            if deadline is not None and time.time() >= deadline:
                _save_partial(model, optimizer, directory, phase, step-1, history)
                raise TimeoutError('Training time limit reached; partial state saved to time-limit.pt')
            model.train()
            optimizer.zero_grad(set_to_none=True)
            if batch_size is not None:
                count = len(full_data['text'])
                if 'growth_new_start' in full_data:
                    orbit_index, _ = orbit_batch(step, None if config.image_field else
                        full_data.get('framing_recipe', {}).get('every_steps'), orbit_recipe)
                    rows = growth_batch_rows(count, full_data['growth_new_start'], batch_size,
                                             orbit_index is not None, full_data['text'].device)
                elif streamed:
                    epoch, batch_index = divmod(step - 1, epoch_steps)
                    if order is None or not batch_index:
                        generator = torch.Generator(device=full_data['text'].device)
                        generator.manual_seed(731566 + epoch)
                        order = torch.randperm(count, generator=generator, device=full_data['text'].device)
                    offset = batch_index * batch_size
                    rows = order[offset:offset + batch_size]
                else:
                    rows = torch.randperm(count, device=full_data['text'].device)[:batch_size]
                data = subset_training_entries(full_data, rows)
                variants = data.get('text_variants')
            text_input = data['text']
            if variants is not None:
                choices = torch.randint(len(variants) + 1, (len(text_input),), device=text_input.device)
                rows = torch.arange(len(text_input), device=text_input.device)
                alternative = variants[(choices - 1).clamp_min(0), rows]
                text_input = torch.where(choices[:, None] == 0, text_input, alternative)
            text_input = F.dropout(text_input, p=text_dropout, training=model.training)
            image_input, source_alpha, image_targets, orbit_step = training_image_batch(
                data, step, xyz, aligned=bool(config.image_field))
            losses, outputs = cycle_losses(model, data, teacher=phase=='independent',
                                           text_input=text_input, image_input=image_input,
                                           image_targets=image_targets, field_block_size=field_block_size)
            loss = sum(losses.values())
            if high_resolution:
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite cycle loss')
                loss.backward()
                del outputs
            # Keep independent entry points usable after end-to-end fine-tuning.
            if phase in ('joint', 'post_joint'):
                source = image_input
                predicted_rows = None
                if source_recipe is not None:
                    generator = torch.Generator(device=source.device).manual_seed(source_recipe['seed'] + step)
                    source, predicted_rows = degrade_sources(source, source_alpha, data['source_overlay_rgba'],
                        data['source_overlay_weights'], generator, recipe=source_recipe)
                if orbit_step:
                    predicted_rows = torch.ones(len(source), device=source.device, dtype=torch.bool)
                local, outputs = cycle_losses(model, data, teacher=True, image_input=source,
                                              image_targets=image_targets,
                                              multiview_corruption=data.get('multiview_corruption'),
                                              predicted_field_rows=predicted_rows,
                                              retrieval_input=data['image'] if orbit_step else image_input,
                                              field_block_size=field_block_size)
                auxiliary = 0.5 * sum(local.values())
                if high_resolution:
                    if not torch.isfinite(auxiliary):
                        raise RuntimeError('Non-finite cycle loss')
                    auxiliary.backward()
                    del outputs
                else:
                    loss = loss + auxiliary
                if silhouette_recipe and silhouette_recipe['cameras']:
                    field = data['field'] if image_targets is None else image_targets[1]
                    shape_loss = sampled_silhouette_loss(model, source, field, step, silhouette_recipe)
                    if not torch.isfinite(shape_loss):
                        raise RuntimeError('Non-finite silhouette loss')
                    losses['silhouette'] = shape_loss
                    shape_loss = shape_loss * silhouette_recipe['loss_weight']
                    if high_resolution:
                        shape_loss.backward()
                    else:
                        loss = loss + shape_loss
            if not high_resolution:
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite cycle loss')
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()
            if step==1 or step%report_every==0 or step==steps:
                record=dict(phase=phase,step=step,**{k:float(v.detach()) for k,v in losses.items()})
                history.append(record)
                print(phase,step,' '.join(f'{k}={v:.5f}' for k,v in record.items() if isinstance(v,float)),flush=True)
                if (streamed or xyz is not None or 'framing_recipe' in data) and phase == 'post_joint' and step % report_every == 0 and step < steps:
                    _save_partial(model, optimizer, directory, phase, step, history)
                if checkpoint_policy is not CheckpointPolicy.REPORTS:
                    (directory/'progress.json').write_text(json.dumps(record,indent=2))
                    if step != steps:
                        continue
                checkpoint = directory/f'{phase}-{step:05d}'
                model.eval()
                checkpoint.mkdir(exist_ok=True)
                staged = checkpoint / 'training.tmp.pt'
                torch.save(dict(version=1,config=asdict(config),state=model.state_dict(),optimizer=optimizer.state_dict(),
                                phase=phase,step=step,history=history), staged)
                staged.replace(checkpoint / 'training.pt')
                if checkpoint_policy is CheckpointPolicy.TRAINING_ONLY:
                    continue
                save_modules(model,checkpoint)
                with torch.no_grad():
                    _,outputs = cycle_losses(model,data)
                    torch.save({k:v.cpu() for k,v in outputs.items()},checkpoint/'intermediates.pt')
                preview(model,data,checkpoint/'preview.png')
    (directory/'history.json').write_text(json.dumps(history,indent=2))
    return model,history


def train_direct(data, config, steps=600, batch=768, lr=0.002, device='cpu', deadline=None):
    model = DirectField(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=lr)
    fields = data['field'].to(device).flatten(1,3)
    vectors = data['text'].to(device)
    n = config.field_side
    axis = torch.linspace(-1,1,n,device=device)
    xyz = torch.stack(torch.meshgrid(axis,axis,axis,indexing='ij'),-1).reshape(-1,3)
    # Fixed split of coordinates, including occupied and empty nodes. No holdout
    # grid nodes enter training; rendered held-out cameras are also reported.
    ids = torch.arange(n**3,device=device)
    train_ids = ids[ids%5!=0]
    held_ids = ids[ids%5==0]
    occupied = [train_ids[fields[i,train_ids,3]>0] for i in range(len(fields))]
    history=[]
    for step in range(1,steps+1):
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError('Training time limit reached during coordinate-field fitting')
        object_ids = torch.arange(batch,device=device)%len(fields)
        point_ids = train_ids[torch.randint(len(train_ids),(batch,),device=device)]
        for i,choices in enumerate(occupied):
            rows = torch.nonzero((object_ids==i)&(torch.arange(batch,device=device)%2==0)).flatten()
            if len(choices):
                point_ids[rows] = choices[torch.randint(len(choices),(len(rows),),device=device)]
        y = fields[object_ids,point_ids]
        optimizer.zero_grad(set_to_none=True)
        loss = field_loss(model(xyz[point_ids],vectors[object_ids]),y)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite direct-field loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        if step==1 or step%100==0 or step==steps:
            with torch.no_grad():
                validation = torch.stack([field_loss(model(xyz[held_ids],v.expand(len(held_ids),-1)),f[held_ids])
                                          for v,f in zip(vectors,fields)]).mean()
            history.append(dict(step=step,train=float(loss.detach()),heldout=float(validation)))
            print('direct',history[-1],flush=True)
    model.eval()
    with torch.no_grad():
        predicted = torch.stack([torch.cat([model(x,v.expand(len(x),-1)) for x in xyz.split(1024)]) for v in vectors])
    return model,predicted.reshape(-1,n,n,n,4),history


@torch.no_grad()
def preview(model,data,path):
    import matplotlib.pyplot as plt
    model.eval()
    outputs = model(data['text'])
    fields = render_field(outputs[model.field_key],side=model.config.image_side)
    panels = [data['image'],outputs['text_to_image']]
    labels = ['Mesh target','Text → image']
    if 'image_to_multiview' in outputs:
        panels.extend([data['multiview'],outputs['image_to_multiview']])
        labels.extend(['Six mesh views','Image → six views'])
    panels.extend([fields,outputs['field_to_image']])
    labels.extend(['Predicted field rendered','Field → image (learned)'])
    fig,axes=plt.subplots(len(data['text']),len(panels),figsize=(2.5*len(panels),2.7*len(data['text'])),squeeze=False)
    for row in range(len(data['text'])):
        for ax,panel,label in zip(axes[row],panels,labels):
            ax.imshow(panel[row].detach().cpu().clamp(0,1),origin='lower'); ax.set_title(label,fontsize=9); ax.axis('off')
    fig.tight_layout();fig.savefig(path,dpi=120);plt.close(fig)


@torch.no_grad()
def evaluate(model,data,direct_fields):
    model.eval()
    outputs=model(data['text'])
    independent_text = model.stages['image_to_text'](data['image'])
    independent_model_text = model.run(data['field'],start='field_to_image')
    report = {}
    for i,spec in enumerate(data['specs']):
        row = {}
        for label,field in [('teacher',data['field']),('direct',direct_fields),('cycle',outputs[model.field_key])]:
            row[label+'_iso_psnr'] = psnr(render_field(field[i:i+1],side=model.config.image_side),data['image'][i:i+1])
            images = torch.stack([render_field(field[i:i+1],yaw,pitch,model.config.image_side)[0] for yaw,pitch in ((31,17),(211,-23),(77,52))])
            row[label+'_novel_camera_psnr'] = psnr(images,data['heldout'][i])
            foreground = (data['heldout'][i]-data['heldout'].new_tensor((0.068,0.073,0.101))).abs().amax(-1)>1e-5
            row[label+'_foreground_psnr'] = psnr(images[foreground],data['heldout'][i][foreground])
        row['first_image_psnr'] = psnr(outputs['text_to_image'][i],data['image'][i])
        row['last_image_psnr'] = psnr(outputs['field_to_image'][i],data['image'][i])
        row['six_view_psnr'] = psnr(outputs['image_to_multiview'][i],data['multiview'][i])
        row['embedding_mse'] = float(F.mse_loss(outputs['image_to_text'][i],data['text'][i]))
        row['embedding_cosine'] = float(F.cosine_similarity(outputs['image_to_text'][i:i+1],data['text'][i:i+1]))
        row['independent_image_to_text_cosine'] = float(F.cosine_similarity(independent_text[i:i+1],data['text'][i:i+1]))
        row['independent_field_to_text_cosine'] = float(F.cosine_similarity(independent_model_text[i:i+1],data['text'][i:i+1]))
        report[spec['name']] = row
    return report


@torch.no_grad()
def residual_scores(prediction, target, mask):
    """RGB RMSE and RMS first-differences of residuals within a fixed mask.

    Both are lower-is-better, in RGB [0,1] units, without dB conversion. Adjacent
    pairs must lie wholly inside the region, excluding foreground/background edges.
    Difference RMS is sensitive to high-frequency errors, not a pure noise estimate:
    missing geometry and misplaced details can increase it too.
    """
    residual = prediction - target
    if prediction.shape != target.shape or mask.shape != target.shape[:-1]:
        raise ValueError('Prediction, target, and region shapes must agree')
    if not mask.any():
        raise ValueError('The evaluated region must contain pixels')
    dx = residual[..., :, 1:, :] - residual[..., :, :-1, :]
    dy = residual[..., 1:, :, :] - residual[..., :-1, :, :]
    mx = mask[..., :, 1:] & mask[..., :, :-1]
    my = mask[..., 1:, :] & mask[..., :-1, :]
    pairs = mx.sum() + my.sum()
    if not pairs:
        raise ValueError('The evaluated region needs adjacent pixels')
    high_frequency = ((dx.square()*mx[..., None]).sum() +
                      (dy.square()*my[..., None]).sum()) / (3*pairs)
    return dict(rmse=float(residual[mask].square().mean().sqrt()),
                difference_rms=float(high_frequency.sqrt()))


@torch.no_grad()
def noise_diagnostics(model, data):
    """Use fixed mesh-derived foreground/background masks for both compared models."""
    model.eval()
    report = {}
    background = data['image'].new_tensor(BACKGROUND)
    device = next(model.parameters()).device
    for start in range(0, len(data['specs']), 8):
        outputs = model(data['text'][start:start + 8].to(device))
        for index, spec in enumerate(data['specs'][start:start + 8]):
            i = start + index
            physical = torch.stack([render_field(outputs[model.field_key][index:index+1], yaw, pitch,
                                    model.config.image_side)[0]
                                    for yaw, pitch in ((31,17), (211,-23), (77,52))]).to(data['image'].device)
            row = {}
            for label, prediction, target in (
                    ('text_image', outputs['text_to_image'][index].to(data['image'].device), data['image'][i]),
                    ('learned_image', outputs['field_to_image'][index].to(data['image'].device), data['image'][i]),
                    ('physical_novel', physical, data['heldout'][i])):
                foreground = (target-background).abs().amax(-1) > 1e-5
                for region, mask in (('foreground', foreground), ('background', ~foreground)):
                    scores = residual_scores(prediction, target, mask)
                    row.update({f'{label}_{region}_{key}': value for key,value in scores.items()})
            report[spec['name']] = row
    return report


@torch.no_grad()
def capacity_preview(reference, larger, data, path, reference_label=None, comparison_label=None):
    """Fixed camera, RGB scale, and residual magnification for both models."""
    import matplotlib.pyplot as plt
    reference.eval(); larger.eval()
    reference_label = reference_label or f'Width {reference.config.width}'
    comparison_label = comparison_label or f'Width {larger.config.width}'
    small, wide = reference(data['text']), larger(data['text'])
    reference_views = render_field(small['multiview_to_field'], 31, 17, reference.config.image_side)
    larger_views = render_field(wide['multiview_to_field'], 31, 17, larger.config.image_side)
    fig, axes = plt.subplots(len(data['specs']), 8, figsize=(20, 2.6*len(data['specs'])), squeeze=False)
    panels = (data['image'], small['text_to_image'], wide['text_to_image'],
              (small['text_to_image']-data['image']).abs()*4,
              (wide['text_to_image']-data['image']).abs()*4,
              data['heldout'][:,0], reference_views, larger_views)
    titles = ('Mesh target', f'{reference_label}: text → image', f'{comparison_label}: text → image',
              f'{reference_label}: |error| ×4', f'{comparison_label}: |error| ×4',
              'Novel-camera mesh', f'{reference_label}: physical field', f'{comparison_label}: physical field')
    for i, spec in enumerate(data['specs']):
        for ax, images, title in zip(axes[i], panels, titles):
            ax.imshow(images[i].detach().cpu().clamp(0,1), origin='lower')
            ax.set_title(title, fontsize=9); ax.axis('off')
        axes[i,0].set_title(spec['name']+'\n'+titles[0], fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


@torch.no_grad()
def multiview_preview(reference, larger, data, path, reference_label=None, comparison_label=None):
    """Show the six-view target and both image-to-six-view predictions explicitly."""
    import matplotlib.pyplot as plt
    reference.eval(); larger.eval()
    reference_label = reference_label or f'Width {reference.config.width}'
    comparison_label = comparison_label or f'Width {larger.config.width}'
    small = reference(data['text'])['image_to_multiview']
    wide = larger(data['text'])['image_to_multiview']
    fig, axes = plt.subplots(len(data['specs']), 3, figsize=(14, 2.8*len(data['specs'])), squeeze=False)
    for i, spec in enumerate(data['specs']):
        panels = (data['multiview'][i], small[i], wide[i])
        titles = (spec['name']+' — mesh six-view target',
                  f'{reference_label}: image → six views\nPSNR (Higher is better): {psnr(small[i],data["multiview"][i]):.2f} dB (Higher is better)',
                  f'{comparison_label}: image → six views\nPSNR (Higher is better): {psnr(wide[i],data["multiview"][i]):.2f} dB (Higher is better)')
        for ax, panel, title in zip(axes[i],panels,titles):
            ax.imshow(panel.detach().cpu().clamp(0,1),origin='lower')
            ax.set_title(title,fontsize=9); ax.axis('off')
    fig.tight_layout(); fig.savefig(path,dpi=120); plt.close(fig)
