"""Larger global latents using channel groups that each span the whole spatial grid."""
from functools import partial
import json

import torch
from torch import nn

import latent_growth
import overnight_models as models

pipeline=models.pipeline
DATA=pipeline.training.DATA


class GroupedProjection(nn.Linear):
    """Independent dense projections of full-spatial channel groups."""
    def __init__(self, inputs, outputs, groups):
        assert inputs%groups==0 and outputs%groups==0
        super().__init__(inputs//groups,outputs)
        self.groups=groups

    def forward(self, value):
        inputs=value.reshape(-1,self.groups,self.in_features).transpose(0,1)
        weights=self.weight.reshape(self.groups,-1,self.in_features)
        projected=torch.bmm(inputs,weights.transpose(1,2)).transpose(0,1).flatten(1)
        return projected+self.bias.to(projected.dtype)


class LatentResidual(nn.Module):
    """A global image-code correction initialized to preserve the parent code."""
    def __init__(self, dim):
        super().__init__()
        rank = min(256, dim//4)
        self.down = nn.Linear(dim, rank)
        self.up = nn.Linear(rank, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, code):
        return code + self.up(self.down(code).relu())


def build_model(dim, *, variant='grouped8'):
    extra_image_conv = '_imageconv' in variant
    extra_latent_mix = '_latentmix' in variant
    variant = variant.replace('_imageconv', '').replace('_latentmix', '')
    groups={'grouped8':8,'grouped16':16,'grouped16_seed16':16}[variant]
    # Construct only a small temporary latent before creating the new grouped
    # projections. This avoids ever allocating the enormous ungrouped matrices.
    model=models.build_model(64,volume=True,grid16=True)
    image_channels=max(64,dim//256)
    seed_channels=max(32,dim//512)
    model.field_encoder=nn.Sequential(GroupedProjection(16*16**3,dim,groups),nn.LayerNorm(dim))
    if image_channels!=64:
        model.image_encoder[0][5]=nn.Conv2d(32,image_channels,3,stride=2,padding=1)
    if extra_image_conv:
        convolution = nn.Conv2d(image_channels, image_channels, 3, padding=1)
        nn.init.dirac_(convolution.weight)
        nn.init.zeros_(convolution.bias)
        layers = list(model.image_encoder[0].children())
        model.image_encoder[0] = nn.Sequential(*layers[:-1], convolution, nn.ReLU(), layers[-1])
    model.image_encoder[1]=GroupedProjection(image_channels*16**2,dim,groups)
    model.image_encoder[2]=nn.LayerNorm(dim)
    if extra_latent_mix:
        model.image_encoder.append(LatentResidual(dim))
    if variant=='grouped16_seed16':
        seed_channels=max(4,dim//16**3)
        model.planes=nn.Sequential(
            GroupedProjection(dim,seed_channels*16**3,groups),nn.ReLU(),
            nn.Unflatten(1,(seed_channels,16,16,16)),
            nn.ConvTranspose3d(seed_channels,16,4,stride=2,padding=1),nn.ReLU(),
            nn.ConvTranspose3d(16,8,4,stride=2,padding=1),
        )
    else:
        model.planes[0]=GroupedProjection(dim,seed_channels*8**3,groups)
        model.planes[2]=nn.Unflatten(1,(seed_channels,8,8,8))
        if seed_channels!=32:
            model.planes[3]=nn.ConvTranspose3d(seed_channels,32,4,stride=2,padding=1)
    return model


@torch.no_grad()
def initialized(dim, source, variant):
    model=build_model(dim,variant=variant)
    previous,_=latent_growth.source_state(source)
    reused=[]
    for name,value in model.state_dict().items():
        source_name=name
        if variant=='grouped16_seed16' and 'planes.7.weight' in previous:
            if name.startswith('planes.3.'):
                source_name=name.replace('planes.3.','planes.5.',1)
            if name.startswith('planes.5.'):
                source_name=name.replace('planes.5.','planes.7.',1)
        old=previous.get(source_name)
        if old is None:continue
        # Projection and normalization layers change their representation.
        if name.startswith(('field_encoder.','image_encoder.1.','image_encoder.2.','planes.0.')):
            continue
        if value.shape==old.shape:
            value.copy_(old);reused.append(name)
        elif name in ('image_encoder.0.5.weight','image_encoder.0.5.bias','planes.3.weight'):
            assert value.ndim==old.ndim and value.shape[1:]==old.shape[1:]
            count=min(value.shape[0],old.shape[0])
            value[:count].copy_(old[:count]);reused.append(name+' (overlapping channels)')
    print(f'Reused compatible tensors from {source}: {reused}',flush=True)
    return model


def train(number, *, dim, source, variant='grouped8', rate=.0011, field_steps=None, image_steps=None, image_voxel_supervision=None):
    prior=json.loads((DATA/str(source)/'provenance.json').read_text())
    groups={'grouped8':8,'grouped16':16,'grouped16_seed16':16}[variant]
    if image_voxel_supervision is None:
        image_voxel_supervision=prior.get('architecture',{}).get('image_voxel_supervision',False)
    from daytime_image_teacher import image_voxel_loss
    pipeline.main(
        number=number,dim=dim,model_factory=partial(initialized,source=source,variant=variant),
        encoder_kind='overnight_spatial',host_cache=True,
        extra_field_loss=models.color.voxel_color_loss,extra_image_loss=models.image_render_loss,
        extra_image_target_loss=image_voxel_loss if image_voxel_supervision else None,
        learning_rate_scale=rate/.0011,field_steps_override=field_steps,image_steps_override=image_steps,
        color_supervision=(f'{groups} independent channel groups span the full spatial encoder and decoder grids. '
                           f'The latent has {dim:,} values; decoder seed is {16 if variant=="grouped16_seed16" else 8}³. New grouped projections are initialized from scratch; '
                           f'compatible convolution and RGBA weights are reused from {source}. ' +
                           ('Retain direct image-to-voxel target supervision.' if image_voxel_supervision else '')),
        record_extra=dict(baseline=source,prompt_set=prior['prompt_set'],parent_experiment=source,
                          initialization='compatible_convolutions',
                          architecture=dict(volume=True,grid16=True,chroma=True,image_render=True,
                                            dim=dim,rate=rate,variant=variant,groups=groups,
                                            field_steps=field_steps,image_steps=image_steps)),
    )
