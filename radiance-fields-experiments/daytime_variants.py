"""Larger global latents using channel groups that each span the whole spatial grid."""
from functools import partial
import math
import json

import torch
from torch import nn
from torch.nn import functional as F

import latent_growth
import overnight_models as models

pipeline=models.pipeline
DATA=pipeline.training.DATA
VIEW_CAMERAS = ((0, 0), (90, 0), (0, 90), (180, 0), (270, 0), (0, -90))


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


class LatentDenoiser(nn.Module):
    """Two shared residual denoising updates with identity initialization."""
    def __init__(self, dim):
        super().__init__()
        rank = min(256, dim//4)
        self.denoise_down = nn.Linear(dim, rank)
        self.denoise_up = nn.Linear(rank, dim)
        nn.init.zeros_(self.denoise_up.weight)
        nn.init.zeros_(self.denoise_up.bias)

    def forward(self, code):
        if self.training:
            code = code + .05 * torch.randn_like(code)
        for _ in range(2):
            code = code + self.denoise_up(self.denoise_down(code).relu())
        return code


class SpatialDenoise(nn.Module):
    """A local opacity-weighted denoising pass selected on seen scenes."""
    def __init__(self, strength=.5):
        super().__init__()
        self.register_buffer('strength', torch.tensor(strength))

    def forward(self, field):
        alpha = field[..., 3:4]
        values = torch.cat((field[..., :3] * alpha, alpha), dim=-1).movedim(-1, 1)
        blurred = F.avg_pool3d(values, 3, stride=1, padding=1, count_include_pad=False).movedim(1, -1)
        opacity = alpha.lerp(blurred[..., 3:4], self.strength)
        color = (values.movedim(1, -1)[..., :3].lerp(blurred[..., :3], self.strength) /
                 opacity.clamp_min(1e-5)).clamp(0, 1)
        return torch.cat((color, opacity), dim=-1)


class LatentViewFeedback(nn.Module):
    """Decode three orthogonal RGBA views from the latent and lift them into voxels."""
    CAMERAS = ((0, 0), (90, 0), (0, 90))

    def __init__(self, dim):
        super().__init__()
        rank = min(128, dim)
        self.view_down = nn.Linear(dim, rank)
        self.view_up = nn.Linear(rank, 3*4*16*16)
        self.field_down = nn.Linear(16, 16)
        self.field_up = nn.Linear(16, 4)
        nn.init.zeros_(self.field_up.weight)
        nn.init.zeros_(self.field_up.bias)
        xyz = torch.stack(torch.meshgrid(*[torch.linspace(-1, 1, 64)]*3, indexing='ij'), dim=-1)
        grids = []
        for yaw, pitch in self.CAMERAS:
            yaw, pitch = math.radians(yaw), math.radians(pitch)
            right = xyz.new_tensor([math.cos(yaw), 0, -math.sin(yaw)])
            up = xyz.new_tensor([-math.sin(yaw)*math.sin(pitch), math.cos(pitch), -math.cos(yaw)*math.sin(pitch)])
            grids.append(torch.stack((xyz @ right, xyz @ up), dim=-1).reshape(-1, 1, 2) / 1.08)
        self.register_buffer('grids', torch.stack(grids), persistent=False)
        self.views = None

    def forward(self, field, code):
        batch = len(code)
        self.views = self.view_up(self.view_down(code).relu()).float().sigmoid().reshape(batch, 3, 4, 16, 16)
        projections = F.grid_sample(self.views.reshape(batch*3, 4, 16, 16),
                                    self.grids.repeat(batch, 1, 1, 1), align_corners=False)
        projections = projections.reshape(batch, 12, 64, 64, 64).movedim(1, -1)
        features = torch.cat((field, projections), dim=-1)
        correction = self.field_up(self.field_down(features).relu()).float().tanh()
        return (torch.logit(field.clamp(1e-6, 1-1e-6)) + 2*correction).sigmoid()


class PreViewVoxelFeedback(nn.Module):
    """Lift the generated pre-latent silhouettes and RGB into the decoded 3D grid."""
    def __init__(self, view_count):
        super().__init__()
        self.view_count = view_count
        self.field_down = nn.Linear(4+4*view_count, 16)
        self.field_up = nn.Linear(16,4)
        nn.init.zeros_(self.field_up.weight)
        nn.init.zeros_(self.field_up.bias)
        xyz = torch.stack(torch.meshgrid(*[torch.linspace(-1,1,64)]*3,indexing='ij'),dim=-1)
        grids = []
        for yaw,pitch in VIEW_CAMERAS[:view_count]:
            yaw,pitch=math.radians(yaw),math.radians(pitch)
            right=xyz.new_tensor([math.cos(yaw),0,-math.sin(yaw)])
            up=xyz.new_tensor([-math.sin(yaw)*math.sin(pitch),math.cos(pitch),-math.cos(yaw)*math.sin(pitch)])
            grids.append(torch.stack((xyz@right,xyz@up),dim=-1).reshape(-1,1,2)/1.08)
        self.register_buffer('grids',torch.stack(grids),persistent=False)

    def forward(self,field,views):
        batch=len(field)
        projections=F.grid_sample(views[:batch].reshape(batch*self.view_count,4,16,16).float(),
                                  self.grids.repeat(batch,1,1,1),align_corners=False)
        projections=projections.reshape(batch,4*self.view_count,64,64,64).movedim(1,-1)
        correction=self.field_up(self.field_down(torch.cat((field,projections),dim=-1)).relu()).float().tanh()
        return (torch.logit(field.clamp(1e-6,1-1e-6))+2*correction).sigmoid()


class SourceVoxelFeedback(nn.Module):
    """Lift the observed image into the decoded grid and learn a bounded correction."""
    def __init__(self, width=16, residual=False):
        super().__init__()
        self.residual = residual
        yaw, pitch = map(math.radians, pipeline.ISO)
        xyz = torch.stack(torch.meshgrid(*[torch.linspace(-1, 1, 64)]*3, indexing='ij'), dim=-1)
        right = xyz.new_tensor([math.cos(yaw), 0, -math.sin(yaw)])
        up = xyz.new_tensor([-math.sin(yaw)*math.sin(pitch), math.cos(pitch), -math.cos(yaw)*math.sin(pitch)])
        forward = xyz.new_tensor([-math.sin(yaw)*math.cos(pitch), -math.sin(pitch), -math.cos(yaw)*math.cos(pitch)])
        grid = torch.stack((xyz @ right, xyz @ up), dim=-1).reshape(1, -1, 1, 2) / 1.08
        self.register_buffer('grid', grid, persistent=False)
        self.register_buffer('depth', (xyz @ forward)[None, ..., None] / math.sqrt(3), persistent=False)
        self.down = nn.Linear(13 if residual else 9, width)
        self.up = nn.Linear(width, 4)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, field, image):
        image = image - image.new_tensor(pipeline.BACKGROUND)
        lifted = F.grid_sample(image.permute(0, 3, 1, 2), self.grid.expand(len(image), -1, -1, -1),
                               align_corners=False, mode='bilinear').reshape(len(image), 3, 64, 64, 64).movedim(1, -1)
        foreground = lifted.abs().amax(-1, keepdim=True)
        features = [field, lifted, foreground, self.depth.expand(len(image), -1, -1, -1, -1)]
        if self.residual:
            rendered, opacity = pipeline.render_field(field, *pipeline.ISO, side=32, steps=32, return_alpha=True)
            rendered = torch.cat((rendered-rendered.new_tensor(pipeline.BACKGROUND), opacity[..., None]), dim=-1)
            projected = F.grid_sample(rendered.permute(0, 3, 1, 2), self.grid.expand(len(image), -1, -1, -1),
                                      align_corners=False).reshape(len(image), 4, 64, 64, 64).movedim(1, -1)
            features.extend((lifted-projected[..., :3], projected[..., 3:]))
        features = torch.cat(features, dim=-1)
        correction = self.up(self.down(features).relu()).float().tanh()
        return (torch.logit(field.clamp(1e-6, 1-1e-6)) + 2*correction).sigmoid()


class MultiviewFeedback(nn.Module):
    """Predict three 16px RGBA views and feed them back before latent projection."""
    def __init__(self, channels, view_count=3):
        super().__init__()
        self.view_channels = 4*view_count
        self.view_head = nn.Conv2d(channels, self.view_channels, 3, padding=1)
        self.feedback = nn.Conv2d(self.view_channels, channels, 3, padding=1)
        nn.init.zeros_(self.feedback.weight)
        nn.init.zeros_(self.feedback.bias)
        self.views = None

    def forward(self, features):
        self.views = self.view_head(features).sigmoid()
        return features + self.feedback(self.views)


class GlobalMultiviewFeedback(MultiviewFeedback):
    """Give the view generator access to the complete source feature grid."""
    def __init__(self, channels, view_count=3):
        super().__init__(channels, view_count)
        self.global_down = nn.Linear(channels*16*16, 128)
        self.global_up = nn.Linear(128, self.view_channels*16*16)
        nn.init.zeros_(self.global_up.weight)
        nn.init.zeros_(self.global_up.bias)

    def forward(self, features):
        global_views = self.global_up(self.global_down(features.flatten(1)).relu()).reshape(-1, self.view_channels, 16, 16)
        self.views = (self.view_head(features) + global_views).sigmoid()
        return features + self.feedback(self.views)


def build_model(dim, *, variant='grouped8'):
    extra_image_conv = '_imageconv' in variant
    extra_latent_mix = '_latentmix' in variant
    pre_view_voxel = '_previewvoxel' in variant
    six_views = '_sixviews' in variant
    global_feedback = '_globalviewfeedback' in variant
    multiview_feedback = '_viewfeedback' in variant or global_feedback or six_views
    denoise = '_denoise' in variant
    source_residual = '_sourceresidual' in variant
    source_wide = '_sourcewide' in variant
    source_feedback = '_sourcefeedback' in variant or source_wide or source_residual
    latent_views = '_latentviews' in variant
    spatial_denoise = '_spatialdenoise' in variant
    variant = variant.replace('_imageconv', '').replace('_latentmix', '').replace('_viewfeedback', '').replace('_globalviewfeedback', '').replace('_sixviews', '').replace('_previewvoxel', '').replace('_denoise', '').replace('_sourcefeedback', '').replace('_sourcewide', '').replace('_sourceresidual', '').replace('_latentviews', '').replace('_spatialdenoise', '')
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
    if multiview_feedback:
        layers = list(model.image_encoder[0].children())
        model.image_encoder[0] = nn.Sequential(*layers[:-1], (GlobalMultiviewFeedback if global_feedback else MultiviewFeedback)(image_channels, 6 if six_views else 3), layers[-1])
    model.image_encoder[1]=GroupedProjection(image_channels*16**2,dim,groups)
    model.image_encoder[2]=nn.LayerNorm(dim)
    if extra_latent_mix:
        model.image_encoder.append(LatentResidual(dim))
    if denoise:
        model.image_encoder.append(LatentDenoiser(dim))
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
    if pre_view_voxel:
        if not multiview_feedback:
            raise ValueError('Pre-view voxel feedback requires a view generator')
        model.pre_view_voxel = PreViewVoxelFeedback(6 if six_views else 3)
    if latent_views:
        model.latent_view_feedback = LatentViewFeedback(dim)
    if source_feedback:
        model.image_feedback = SourceVoxelFeedback(width=32 if source_wide else 16, residual=source_residual)
    if spatial_denoise:
        model.image_denoise = SpatialDenoise()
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
