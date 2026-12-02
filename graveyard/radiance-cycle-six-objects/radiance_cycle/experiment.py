"""Training, periodic intermediate artifacts, and honest representation diagnostics."""
from dataclasses import asdict
from pathlib import Path
import json
import torch
from torch.nn import functional as F
from .core import (Config, Cycle, DirectField, STAGES, field_loss, render_field,
                   save_modules, ISO, BACKGROUND, FACES)


def psnr(a,b):
    return float(-10*torch.log10(F.mse_loss(a,b).clamp_min(1e-12)))


def targets(data):
    return (data['text'],data['image'],data['multiview'],data['field'],data['image'],data['text'])


def image_reconstruction_loss(prediction, target, foreground_balanced=False):
    if not foreground_balanced:
        return F.mse_loss(prediction,target)
    # Give each object's foreground and background equal influence, regardless
    # of silhouette size. The mask comes only from the ground-truth RGB image.
    foreground=(target-target.new_tensor(BACKGROUND)).abs().amax(-1)>1e-5
    error=(prediction-target).square().mean(-1).flatten(1)
    mask=foreground.flatten(1).to(error.dtype)
    fg_count=mask.sum(1)
    bg_count=(1-mask).sum(1)
    fg=(error*mask).sum(1)/fg_count.clamp_min(1)
    bg=(error*(1-mask)).sum(1)/bg_count.clamp_min(1)
    groups=(fg_count>0).to(error.dtype)+(bg_count>0).to(error.dtype)
    return ((fg+bg)/groups.clamp_min(1)).mean()


def physical_view_loss(field, multiview, face_index, steps=64, foreground_balanced=True):
    """Compare a physically integrated field to one exact cube-face mesh target.

    Cycle through the six faces during training; targets retain full image
    resolution and the same camera/origin convention as the dataset renderer.
    """
    if face_index not in range(len(FACES)):
        raise ValueError('Expected one of the six cube-face indices')
    side=multiview.shape[1]//2
    row,column=divmod(face_index,3)
    target=multiview[:,row*side:(row+1)*side,column*side:(column+1)*side]
    _,yaw,pitch=FACES[face_index]
    rendered=render_field(field,yaw,pitch,side=side,steps=steps)
    return image_reconstruction_loss(rendered,target,foreground_balanced)


def cycle_losses(model, data, foreground_balanced=False, negative_indices=None, contrastive_temperature=0.01, teacher_inputs=False,
                 physical_face=None, physical_steps=64, physical_foreground_balanced=True):
    values = targets(data)
    outputs = ({name:model.stages[name](values[i]) for i,name in enumerate(STAGES)}
               if teacher_inputs else model(data['text']))
    losses = {}
    for i,name in enumerate(STAGES):
        if i==2:
            losses[name]=field_loss(outputs[name],values[i+1])
        elif i in (0,1,3):
            losses[name]=image_reconstruction_loss(outputs[name],values[i+1],foreground_balanced)
        else:
            losses[name]=F.mse_loss(outputs[name],values[i+1])
    losses['image_cycle'] = (data['text'].new_zeros(()) if teacher_inputs else
                             F.mse_loss(outputs['field_to_image'],outputs['text_to_image']))
    if negative_indices is not None:
        from .contrastive import MATCHING_STAGES,object_matching_loss
        losses['object_contrastive']=sum(object_matching_loss(outputs[stage],data[target],negative_indices,kind,
                                        contrastive_temperature) for stage,target,kind in MATCHING_STAGES)/len(MATCHING_STAGES)
    if physical_face is not None:
        losses['physical_render']=physical_view_loss(outputs['multiview_to_field'],data['multiview'],
            physical_face,physical_steps,physical_foreground_balanced)
    return losses,outputs


def train_cycle(data, config, directory, steps=2000, report_every=250, lr=0.0002, device='cpu', seed=731566,
                cycle_weight=1.0, foreground_balanced=False, checkpoint_every=None,
                contrastive_weight=0.0, contrastive_negatives=3, contrastive_temperature=0.01, pretrain_steps=0,
                joint_lr=None, reset_joint_optimizer=False, joint_teacher_weight=0.0, save_initial_checkpoint=True,
                physical_weight=0.0, physical_steps=64, physical_foreground_balanced=True):
    """Optionally fit each stage on teacher inputs, then jointly fine-tune the same weights.

    steps is the total update count, including pretrain_steps. The default is
    full-chain training from step 1. Optional joint LR/reset and clean-input
    supervision restore the original staged recipe without changing existing callers.
    """
    if steps<1 or report_every<1:
        raise ValueError('steps and report_every must be positive')
    if not 0<=pretrain_steps<steps:
        raise ValueError('pretrain_steps must be between 0 and steps - 1')
    if (joint_lr is not None and joint_lr<=0) or joint_teacher_weight<0:
        raise ValueError('Joint learning rate must be positive and teacher weight nonnegative')
    if reset_joint_optimizer and not pretrain_steps:
        raise ValueError('Optimizer restart requires a pretraining phase')
    if physical_weight<0 or physical_steps<1:
        raise ValueError('Physical render weight must be nonnegative and ray steps positive')
    if cycle_weight<0:
        raise ValueError('cycle_weight must be nonnegative')
    checkpoint_every=report_every if checkpoint_every is None else checkpoint_every
    if checkpoint_every<1:
        raise ValueError('checkpoint_every must be positive')
    if contrastive_weight<0 or contrastive_negatives<0 or contrastive_temperature<=0:
        raise ValueError('Invalid contrastive weight, negative count, or temperature')
    loss_config=dict(cycle_weight=cycle_weight,foreground_balanced=foreground_balanced,
                     contrastive_weight=contrastive_weight,contrastive_negatives=contrastive_negatives,
                     contrastive_temperature=contrastive_temperature,joint_teacher_weight=joint_teacher_weight,
                     physical_weight=physical_weight,physical_steps=physical_steps,
                     physical_foreground_balanced=physical_foreground_balanced)
    object_ids=[s.get('id',s['name']) for s in data['specs']] if contrastive_weight>0 else None
    negative_rng=torch.Generator().manual_seed(seed+1)
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    data = {k:v.to(device) if torch.is_tensor(v) else v for k,v in data.items()}
    torch.manual_seed(seed)
    model = Cycle(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=lr)
    history=[]
    for step in range(1,steps+1):
        phase='pretrain' if step<=pretrain_steps else 'joint'
        if pretrain_steps and step==pretrain_steps+1:
            next_lr=lr if joint_lr is None else joint_lr
            if reset_joint_optimizer:
                optimizer=torch.optim.Adam(model.parameters(),lr=next_lr)
            else:
                for group in optimizer.param_groups:
                    group['lr']=next_lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        # Pretraining: independent teacher-input transitions. Fine-tuning:
        # one connected chain consuming predictions from its predecessors.
        negative_indices=None
        if contrastive_weight>0:
            from .contrastive import sample_target_indices
            negative_indices=sample_target_indices(object_ids,contrastive_negatives,negative_rng)
        physical_face=(step-1)%len(FACES) if physical_weight>0 else None
        losses,_ = cycle_losses(model,data,foreground_balanced,negative_indices,contrastive_temperature,
                                teacher_inputs=phase=='pretrain',physical_face=physical_face,
                                physical_steps=physical_steps,physical_foreground_balanced=physical_foreground_balanced)
        loss = sum(value for name,value in losses.items() if name not in ('image_cycle','object_contrastive','physical_render'))
        loss = loss+cycle_weight*losses['image_cycle']+contrastive_weight*losses.get('object_contrastive',0)
        loss=loss+physical_weight*losses.get('physical_render',0)
        if phase=='joint' and joint_teacher_weight>0:
            local,_=cycle_losses(model,data,foreground_balanced,negative_indices,contrastive_temperature,teacher_inputs=True,
                physical_face=physical_face,physical_steps=physical_steps,
                physical_foreground_balanced=physical_foreground_balanced)
            teacher_loss=sum(value for name,value in local.items() if name not in ('image_cycle','object_contrastive','physical_render'))
            teacher_loss=teacher_loss+contrastive_weight*local.get('object_contrastive',0)
            teacher_loss=teacher_loss+physical_weight*local.get('physical_render',0)
            loss=loss+joint_teacher_weight*teacher_loss
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite cycle loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step()
        if step==1 or step%report_every==0 or step==steps or step in (pretrain_steps,pretrain_steps+1):
            record=dict(phase=phase,step=step,**{k:float(v.detach()) for k,v in losses.items()})
            history.append(record)
            print(phase,step,' '.join(f'{k}={v:.5f}' for k,v in record.items() if isinstance(v,float)),flush=True)
            (directory/'history.json').write_text(json.dumps(history,indent=2))
        if (step==1 and save_initial_checkpoint) or step%checkpoint_every==0 or step==steps or step==pretrain_steps:
            checkpoint = directory/f'{phase}-{step:05d}'
            model.eval()
            save_modules(model,checkpoint)
            torch.save(dict(version=1,training_mode='pretrain_then_joint' if pretrain_steps else 'full_chain',
                            pretrain_steps=pretrain_steps,joint_lr=joint_lr,reset_joint_optimizer=reset_joint_optimizer,
                            loss_config=loss_config,config=asdict(config),
                            state=model.state_dict(),optimizer=optimizer.state_dict(),
                            phase=phase,step=step,history=history),checkpoint/'training.pt')
            with torch.no_grad():
                _,outputs = cycle_losses(model,data,foreground_balanced)
                torch.save({k:v.cpu() for k,v in outputs.items()},checkpoint/'intermediates.pt')
            preview(model,data,checkpoint/'preview.png')
    (directory/'history.json').write_text(json.dumps(history,indent=2))
    return model,history


def sample_field_indices(occupied, train_ids, batch):
    """Balance surface samples within each object, including even-sized datasets."""
    device = train_ids.device
    object_ids = torch.arange(batch,device=device)%len(occupied)
    point_ids = train_ids[torch.randint(len(train_ids),(batch,),device=device)]
    for i,choices in enumerate(occupied):
        rows = torch.nonzero(object_ids==i).flatten()[::2]
        if len(choices):
            point_ids[rows] = choices[torch.randint(len(choices),(len(rows),),device=device)]
    return object_ids,point_ids


def train_direct(data, config, steps=600, batch=768, lr=0.002, device='cpu'):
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
        object_ids,point_ids = sample_field_indices(occupied,train_ids,batch)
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
    fields = render_field(outputs['multiview_to_field'],side=model.config.image_side)
    fig,axes=plt.subplots(len(data['text']),6,figsize=(15,2.7*len(data['text'])),squeeze=False)
    panels = [data['image'],outputs['text_to_image'],data['multiview'],outputs['image_to_multiview'],fields,outputs['field_to_image']]
    labels = ['Mesh target','Text → image','Six mesh views','Image → six views','Predicted field rendered','Field → image (learned)']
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
        for label,field in [('teacher',data['field']),('direct',direct_fields),('cycle',outputs['multiview_to_field'])]:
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
