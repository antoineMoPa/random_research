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
    model.load_state_dict(prior,strict=True)
    return model


def image_voxel_loss(model, codes, target):
    """Use true cached 64³ RGBA supervision on two examples every eighth step."""
    with torch.autocast('cuda',dtype=torch.bfloat16):
        decoded=model.decode(codes)
    alpha=target[...,3]
    prediction=decoded[...,3]
    opacity=F.binary_cross_entropy(prediction,alpha,weight=1+3*alpha)
    dice=1-2*(prediction*alpha).sum()/(prediction+alpha).sum().clamp_min(1e-6)
    residual=decoded[...,:3]-target[...,:3]
    rgb=models.color.weighted_error(residual,alpha)
    detail=models.color.color_detail(residual,alpha)
    return .5*opacity+.5*dice+.25*rgb+.25*detail


def train(number, *, dim, source, variant=None, rate=.00055, field_steps=11639,image_steps=30000):
    previous=json.loads((DATA/str(source)/'provenance.json').read_text())
    assert variant==previous.get('architecture',{}).get('variant')
    pipeline.main(
        number=number,dim=dim,model_factory=partial(initialize,source=source,variant=variant),
        encoder_kind='overnight_spatial',host_cache=True,
        extra_field_loss=models.color.voxel_color_loss,extra_image_loss=models.image_render_loss,
        extra_image_target_loss=image_voxel_loss,image_target_interval=8,image_target_batch=2,
        learning_rate_scale=rate/.0011,field_steps_override=field_steps,image_steps_override=image_steps,
        color_supervision=('Continue the complete voxel and image pipeline; add direct target RGBA, opacity and Dice '
                           'supervision through the frozen decoder every eighth image step.'),
        record_extra=dict(baseline=source,prompt_set=previous['prompt_set'],parent_experiment=source,
                          initialization='continuation',architecture=dict(volume=True,grid16=True,chroma=True,
                          image_render=True,dim=dim,rate=rate,variant=variant,image_voxel_supervision=True,
                          field_steps=field_steps,image_steps=image_steps)),
    )
