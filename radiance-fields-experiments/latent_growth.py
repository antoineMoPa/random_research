"""Reuse 144's weights when widening its global latent, preserving its learned function."""
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

import overnight_models as models
pipeline = models.pipeline
DATA = pipeline.training.DATA


def source_state(number):
    folder = DATA / str(number)
    record = json.loads((folder/'provenance.json').read_text())
    checkpoint = folder/record['checkpoint']
    if checkpoint.is_file():
        assert pipeline.training.digest(checkpoint)==record['checkpoint_sha256']
        return torch.load(checkpoint,weights_only=True,mmap=True,map_location='cpu')['state'],record
    published=DATA.parent/'model-viewer/published'
    manifest=json.loads((published/f'latent-{number}.json').read_text())
    assert manifest['checkpoint_sha256']==record['checkpoint_sha256']
    binary=published/(manifest['checkpoint_sha256']+'.bin')
    assert binary.stat().st_size==manifest['weight_bytes']
    state={}
    for name,item in manifest['tensors'].items():
        array=np.memmap(binary,mode='r',dtype='<f2' if item['dtype']=='float16' else '<f4',
                        offset=item['offset'],shape=tuple(item['shape']))
        state[name]=torch.from_numpy(np.array(array,dtype=np.float32))
    return state,record


@torch.no_grad()
def widen(model, previous, old_dim, new_dim, *, groups=4, noise=.005):
    """Replicate each latent group and divide decoder weights across replicas.

    Replicated codes initially have the same LayerNorm statistics and equivalent
    decoded features. Small zero-sum perturbations allow replicas to diverge.
    """
    assert new_dim>=old_dim and new_dim%old_dim==0 and old_dim%groups==0
    factor=new_dim//old_dim
    width=old_dim//groups
    index=torch.arange(old_dim).reshape(groups,width).repeat(1,factor).flatten()
    encoder_rows={'field_encoder.0.weight','field_encoder.0.bias',
                  'field_encoder.1.weight','field_encoder.1.bias',
                  'image_encoder.1.weight','image_encoder.1.bias',
                  'image_encoder.2.weight','image_encoder.2.bias'}
    state=model.state_dict()
    assert set(state)==set(previous)
    for name,value in state.items():
        old=previous[name]
        if value.shape==old.shape:
            value.copy_(old)
        elif name in encoder_rows:
            assert value.shape[0]==new_dim and old.shape[0]==old_dim
            value.copy_(old.index_select(0,index))
            if name in {'field_encoder.0.weight','image_encoder.1.weight'} and noise:
                scale=float(old.std())*noise
                for group in range(groups):
                    first=group*width*factor
                    for replica in range(1,factor):
                        start=first+replica*width
                        delta=torch.randn_like(value[start:start+width])*scale
                        value[start:start+width].add_(delta)
                        value[first:first+width].sub_(delta)
        elif name=='planes.0.weight':
            assert old.shape[1]==old_dim and value.shape[1]==new_dim
            value.copy_(old.index_select(1,index)/factor)
            if noise:
                scale=float(old.std())*noise/factor
                for group in range(groups):
                    first=group*width*factor
                    for replica in range(1,factor):
                        start=first+replica*width
                        delta=torch.randn_like(value[:,start:start+width])*scale
                        value[:,start:start+width].add_(delta)
                        value[:,first:first+width].sub_(delta)
        else:
            raise ValueError(f'Unexpected tensor shape change: {name}, {old.shape} → {value.shape}')
    return model


@torch.no_grad()
def expand_independent(model, previous, old_dim, new_dim, *, groups=4):
    """Copy the old code channels and add genuinely independent new channels.

    The original decoder columns are preserved. Newly added decoder columns
    begin at 5% of the ordinary random initialization, allowing gradients
    through independent new encoder rows while limiting initial disruption.
    """
    assert new_dim>old_dim and new_dim%groups==0 and old_dim%groups==0
    old_width,new_width=old_dim//groups,new_dim//groups
    slots=(torch.arange(groups)[:,None]*new_width+torch.arange(old_width)).flatten()
    encoder_rows={'field_encoder.0.weight','field_encoder.0.bias',
                  'field_encoder.1.weight','field_encoder.1.bias',
                  'image_encoder.1.weight','image_encoder.1.bias',
                  'image_encoder.2.weight','image_encoder.2.bias'}
    state=model.state_dict()
    assert set(state)==set(previous)
    for name,value in state.items():
        old=previous[name]
        if value.shape==old.shape:
            value.copy_(old)
        elif name in encoder_rows:
            assert value.shape[0]==new_dim and old.shape[0]==old_dim
            if name in ('field_encoder.0.weight','image_encoder.1.weight'):
                for group in range(groups):
                    start=group*new_width
                    fresh=value[start+old_width:start+new_width]
                    old_group=old[group*old_width:(group+1)*old_width]
                    fresh.mul_(old_group.std()/fresh.std().clamp_min(1e-8))
            elif name in ('field_encoder.0.bias','image_encoder.1.bias'):
                for group in range(groups):
                    start=group*new_width
                    value[start+old_width:start+new_width].fill_(old[group*old_width:(group+1)*old_width].mean())
            value.index_copy_(0,slots,old)
        elif name=='planes.0.weight':
            assert old.shape[1]==old_dim and value.shape[1]==new_dim
            value.mul_(.05)
            value.index_copy_(1,slots,old)
        else:
            raise ValueError(f'Unexpected tensor shape change: {name}')
    return model


def build_model(dim):
    return models.build_model(dim,volume=True,grid16=True)


def initialized(dim, source=144, growth_mode="replicate"):
    state,record=source_state(source)
    old=record['latent_dim']
    print(f'Initializing from {source}, latent {old:,} → {dim:,}',flush=True)
    model=build_model(dim)
    if growth_mode=='independent' and dim>old:
        return expand_independent(model,state,old,dim)
    assert growth_mode in ('replicate','independent')
    return widen(model,state,old,dim)


def train(number, *, dim, source=144, rate=.0011, field_steps=None, image_steps=None, growth_mode='replicate'):
    parent=json.loads((DATA/str(source)/'provenance.json').read_text())
    label=f'Reuse {source} weights; latent {parent["latent_dim"]:,} → {dim:,}. '
    if growth_mode=='independent' and dim>parent['latent_dim']:
        label+='Old code channels copied; independent new encoder rows and small new decoder columns. '
    label+='Native volumetric decoder, 16³ encoder features and 144 color/image supervision.'
    pipeline.main(
        number=number,dim=dim,model_factory=partial(initialized,source=source,growth_mode=growth_mode),
        encoder_kind='overnight_spatial',host_cache=True,
        extra_field_loss=models.color.voxel_color_loss,extra_image_loss=models.image_render_loss,
        learning_rate_scale=rate/.0011,color_supervision=label,
        field_steps_override=field_steps,image_steps_override=image_steps,
        record_extra=dict(baseline=source,prompt_set=parent['prompt_set'],
                          initialization=f'{growth_mode}_widened_latent' if dim!=parent['latent_dim'] else 'continuation',
                          parent_experiment=source,
                          architecture=dict(volume=True,grid16=True,chroma=True,image_render=True,
                                            dim=dim,rate=rate,field_steps=field_steps,image_steps=image_steps,growth_mode=growth_mode)),
    )
