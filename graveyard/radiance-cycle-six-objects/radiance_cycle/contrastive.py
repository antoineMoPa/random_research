"""Sample object-ID-safe negatives and compare fixed spatial image/field features."""
from enum import Enum
import torch
from torch.nn import functional as F
from .core import BACKGROUND


class FeatureKind(str,Enum):
    IMAGE='image'
    MULTIVIEW='multiview'
    FIELD='field'


def sample_target_indices(object_ids, negative_count, generator=None):
    """One positive and at most K distinct other object IDs per row, within a batch."""
    if negative_count<0:
        raise ValueError('negative_count must be nonnegative')
    groups={}
    for row,object_id in enumerate(object_ids):
        groups.setdefault(object_id,[]).append(row)
    count=min(negative_count,max(0,len(groups)-1))
    selected=[]
    for row,object_id in enumerate(object_ids):
        candidates=[key for key in groups if key!=object_id]
        order=torch.randperm(len(candidates),generator=generator)[:count].tolist()
        negatives=[]
        for index in order:
            rows=groups[candidates[index]]
            negatives.append(rows[int(torch.randint(len(rows),(1,),generator=generator))])
        selected.append([row,*negatives])
    return torch.tensor(selected,dtype=torch.long)


def object_features(value,kind):
    """Fixed differentiable spatial maps; no classifier, learned encoder, or norm."""
    if kind in (FeatureKind.IMAGE,FeatureKind.MULTIVIEW):
        signal=value-value.new_tensor(BACKGROUND)
        # Spatial RGB and foreground-energy maps suppress high-frequency identity
        # watermarks without using a mask derived from the object's label.
        channels=torch.cat((signal.permute(0,3,1,2),signal.square().mean(-1)[:,None]),dim=1)
        side=(8,8) if kind==FeatureKind.IMAGE else (16,24)
        return F.adaptive_avg_pool2d(channels,side).flatten(1)
    if kind==FeatureKind.FIELD:
        alpha=value[...,3:]
        emitted=torch.cat((value[...,:3]*alpha,alpha),dim=-1)
        return F.adaptive_avg_pool3d(emitted.permute(0,4,1,2,3),(8,8,8)).flatten(1)
    raise ValueError(f'Unsupported feature kind: {kind}')


def object_matching_loss(prediction,target,indices,kind,temperature=0.01):
    if temperature<=0:
        raise ValueError('temperature must be positive')
    predicted=object_features(prediction,kind)
    actual=object_features(target,kind)
    indices=indices.to(prediction.device)
    candidates=actual[indices]
    distance=(predicted[:,None,:]-candidates).square().mean(-1)
    labels=torch.zeros(len(prediction),device=prediction.device,dtype=torch.long)
    return F.cross_entropy(-distance/temperature,labels)


MATCHING_STAGES=(('text_to_image','image',FeatureKind.IMAGE),
                 ('image_to_multiview','multiview',FeatureKind.MULTIVIEW),
                 ('multiview_to_field','field',FeatureKind.FIELD),
                 ('field_to_image','image',FeatureKind.IMAGE))
