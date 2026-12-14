"""Fixed-shape, supervised modules. No hidden lookup of object identity at inference.

Field layout: [batch, X, Y, Z, (R,G,B,alpha_ref)]. alpha_ref is opacity
across one grid spacing h=2/(N-1); sigma=-log(1-alpha_ref)/h.
This is a view-independent emission/absorption field, not an SDF.
Image layout: NHWC RGB, already composited on BACKGROUND.
Six views: -X,+X,-Y,+Y,-Z,+Z, arranged row-major in a 2x3 grid.
"""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import math
import torch
from torch import nn
from torch.nn import functional as F
from .refinement import FieldPatchAttention, ResidualDenoiser
from .image_field import ImageField

BACKGROUND = (0.068, 0.073, 0.101)
FACES = (("-X", 270, 0), ("+X", 90, 0), ("-Y", 0, -90),
         ("+Y", 0, 90), ("-Z", 180, 0), ("+Z", 0, 0))
ISO = (139, 35.26438968)
STAGES = ("text_to_image", "image_to_multiview", "multiview_to_field",
          "field_to_image", "image_to_text")

@dataclass
class Config:
    text_dim: int = 384
    image_side: int = 24
    field_side: int = 20
    tokens: int = 16
    width: int = 48
    heads: int = 4
    blocks: int = 2
    denoiser_width: int = 0
    image_field: str = ''
    decoder_attention_width: int = 0

    def __post_init__(self):
        if min(self.text_dim,self.tokens,self.width,self.heads,self.blocks)<1:
            raise ValueError('Model dimensions must be positive')
        if min(self.image_side,self.field_side)<2:
            raise ValueError('Image and field sides must be at least 2')
        if self.width%self.heads:
            raise ValueError('width must be divisible by heads')
        if self.denoiser_width < 0:
            raise ValueError('denoiser_width must be nonnegative')
        if self.image_field not in ('', 'skip', 'direct') or (self.image_field == 'direct' and self.denoiser_width):
            raise ValueError('Invalid image field configuration')
        if self.decoder_attention_width < 0 or self.decoder_attention_width % 4 or (
            self.decoder_attention_width and self.image_field == 'direct'
        ):
            raise ValueError('Multiview decoder attention width must be a nonnegative multiple of four')

    def shapes(self):
        s, n = self.image_side, self.field_side
        return ((self.text_dim,), (s,s,3), (2*s,3*s,3), (n,n,n,4), (s,s,3), (self.text_dim,))

    def for_stage(self, name):
        return self

    @staticmethod
    def from_dict(values):
        options = dict(values)
        field_width = options.pop('field_width', None)
        if field_width is not None:
            return FieldWidthConfig(**options, field_width=field_width)
        return Config(**options)

    def with_field_width(self, width):
        return self.from_dict(dict(asdict(self), field_width=width))

@dataclass(kw_only=True)
class FieldWidthConfig(Config):
    field_width: int

    def __post_init__(self):
        super().__post_init__()
        if self.field_width < 1 or self.field_width % self.heads:
            raise ValueError('field_width must be positive and divisible by heads')

    def for_stage(self, name):
        return replace(self, width=self.field_width) if name == 'multiview_to_field' else self

class DenseAttention(nn.Module):
    """Dense patch maps, global attention, residual dense layers; no norm layers."""
    def __init__(self, input_shape, output_shape, config, bounded=True, *, decoder_attention_width=0):
        super().__init__()
        self.input_shape, self.output_shape = tuple(input_shape), tuple(output_shape)
        self.tokens, self.width = config.tokens, config.width
        self.in_chunk = math.ceil(math.prod(input_shape)/config.tokens)
        self.out_chunk = math.ceil(math.prod(output_shape)/config.tokens)
        self.input = nn.Linear(self.in_chunk, config.width)
        self.position = nn.Parameter(torch.randn(1,config.tokens,config.width)*0.02)
        self.attention = nn.ModuleList([nn.MultiheadAttention(config.width,config.heads,batch_first=True)
                                       for _ in range(config.blocks)])
        self.dense = nn.ModuleList([nn.Sequential(nn.Linear(config.width,2*config.width),nn.GELU(),
                                   nn.Linear(2*config.width,config.width)) for _ in range(config.blocks)])
        self.token_mix = nn.Linear(config.tokens, config.tokens)
        self.output = nn.Linear(config.width,self.out_chunk)
        self.decoder_attention = (FieldPatchAttention(decoder_attention_width, config.width)
                                  if decoder_attention_width else None)
        self.bounded = bounded

    def forward(self, value):
        if tuple(value.shape[1:]) != self.input_shape:
            raise ValueError(f'Expected [batch,{self.input_shape}], got {tuple(value.shape)}')
        x = value.flatten(1)
        x = F.pad(x,(0,self.tokens*self.in_chunk-x.shape[1])).reshape(-1,self.tokens,self.in_chunk)
        x = F.gelu(self.input(x))+self.position
        for attention, dense in zip(self.attention,self.dense):
            update,_ = attention(x,x,x,need_weights=False)
            x = x+0.5*update
            x = x+0.5*dense(x)
        x = x+self.token_mix(x.transpose(1,2)).transpose(1,2)
        y = self.output(x).flatten(1)[:,:math.prod(self.output_shape)].reshape(-1, *self.output_shape)
        if self.decoder_attention is not None:
            y = y + self.decoder_attention(x, self.output_shape[0]).permute(0, 2, 3, 4, 1)
        if self.bounded:
            y = y.sigmoid()
        return y

class Cycle(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        shapes = config.shapes()
        self.field_key = 'image_to_field' if config.image_field == 'direct' else 'multiview_to_field'
        self.sequence = ('text_to_image', 'image_to_field', 'field_to_image', 'image_to_text') if config.image_field == 'direct' else STAGES
        self.stages = nn.ModuleDict({name:DenseAttention(a,b,
            config.for_stage(name), bounded=i<4,
            decoder_attention_width=config.decoder_attention_width if name == 'multiview_to_field' else 0)
            for i,(name,a,b) in enumerate(zip(STAGES,shapes,shapes[1:])) if name in self.sequence})
        self.image_field = ImageField(config.field_side, direct=config.image_field == 'direct') if config.image_field else None
        self.denoisers = nn.ModuleDict()
        if config.denoiser_width:
            self.denoisers['image_to_multiview'] = ResidualDenoiser(3, config.denoiser_width, atlas=True)
            self.denoisers['multiview_to_field'] = ResidualDenoiser(4, config.denoiser_width)

    def stage(self, name, value, *, source=None):
        if name == 'image_to_field' and self.config.image_field == 'direct':
            return torch.cat([self.image_field(chunk) for chunk in value.split(4)])
        result = self.stages[name](value)
        if name == 'multiview_to_field' and self.config.image_field == 'skip' and source is not None:
            result = torch.cat([self.image_field(image, field) for image, field in zip(source.split(4), result.split(4))])
        if name not in self.denoisers:
            return result
        denoiser = self.denoisers[name]
        if name == 'multiview_to_field':
            block = max(1, 64 // self.config.denoiser_width)
            if len(result) > block:
                return torch.cat([denoiser(chunk) for chunk in result.split(block)])
        return denoiser(result)

    def run(self, value, start="text_to_image", end="image_to_text", *, source=None):
        """Run any contiguous subset, e.g. field -> image -> embedding."""
        first,last = self.sequence.index(start),self.sequence.index(end)
        if first>last:
            raise ValueError('end must follow start')
        for name in self.sequence[first:last+1]:
            if name == 'image_to_multiview':
                source = value
            value = self.stage(name, value, source=source)
        return value

    def forward(self, text):
        outputs = {}
        for name in self.sequence:
            text = self.stage(name, text, source=outputs.get('text_to_image'))
            outputs[name] = text
        return outputs

    def infer_field(self, image):
        start = 'image_to_field' if self.config.image_field == 'direct' else 'image_to_multiview'
        return self.run(image, start=start, end=self.field_key)

    @torch.no_grad()
    def load_finer_field(self, parent):
        """Transfer the field output and input projections to a doubled grid."""
        source = parent.config
        coarse, fine = source.field_side, self.config.field_side
        if replace(self.config, field_side=coarse) != source or fine != 2 * coarse:
            raise ValueError('Field refinement requires the same checkpoint configuration with double the voxel side')
        if coarse % source.tokens:
            raise ValueError('Field refinement requires token boundaries aligned to voxel slices')
        side = torch.arange(fine, device=self.stages['multiview_to_field'].position.device) // 2
        coarse_indices = (((side[:fine // source.tokens, None, None] * coarse
                           + side[None, :, None]) * coarse + side[None, None, :])[..., None] * 4
                          + torch.arange(4, device=side.device)).flatten()
        for name in STAGES:
            old, new = parent.stages[name], self.stages[name]
            state = old.state_dict()
            if name == 'multiview_to_field':
                state['output.weight'] = state['output.weight'].index_select(0, coarse_indices)
                bias = state['output.bias'].index_select(0, coarse_indices)
                # Approximate the smaller reference opacity by scaling low-alpha odds.
                bias[3::4] += math.log((coarse - 1) / (fine - 1))
                state['output.bias'] = bias
            elif name == 'field_to_image':
                state['input.weight'] = state['input.weight'].index_select(1, coarse_indices) / 8
                # Account for that same opacity scaling in the incoming projection.
                state['input.weight'][:, 3::4] *= (fine - 1) / (coarse - 1)
            new.load_state_dict(state)
        self.denoisers.load_state_dict(parent.denoisers.state_dict())

    @torch.no_grad()
    def load_widened_field(self, parent):
        """Copy the parent function into a wider multiview-to-field stage."""
        source = parent.config
        if self.config.with_field_width(None) != source.with_field_width(None):
            raise ValueError('Only field_width may change between checkpoint configurations when widening')
        old, new = (model.stages['multiview_to_field'] for model in (parent, self))
        width = old.width
        if new.width <= width:
            raise ValueError('The field stage must grow')
        for name in STAGES:
            if name != 'multiview_to_field':
                self.stages[name].load_state_dict(parent.stages[name].state_dict())
        self.denoisers.load_state_dict(parent.denoisers.state_dict())
        new.input.weight[:width].copy_(old.input.weight)
        new.input.bias[:width].copy_(old.input.bias)
        new.position[..., :width].copy_(old.position)
        new.token_mix.load_state_dict(old.token_mix.state_dict())
        new.output.weight.zero_()
        new.output.weight[:, :width].copy_(old.output.weight)
        new.output.bias.copy_(old.output.bias)
        heads = source.heads
        head_width = new.width // heads
        old_head_width = width // heads
        layout = torch.arange(new.width, device=new.position.device).reshape(heads, head_width)
        channels = layout[:, :old_head_width].flatten()
        padding = layout[:, old_head_width:].flatten()
        # Preserve each head's dot product after the attention denominator grows.
        query_scale = math.sqrt(head_width / old_head_width)
        for old_attn, new_attn, old_dense, new_dense in zip(
                old.attention, new.attention, old.dense, new.dense):
            for component in range(3):
                rows = component * new.width + channels
                segment = slice(component * width, (component + 1) * width)
                scale = query_scale if component == 0 else 1
                new_attn.in_proj_weight[rows] = 0
                new_attn.in_proj_weight[rows, :width] = old_attn.in_proj_weight[segment] * scale
                new_attn.in_proj_bias[rows] = old_attn.in_proj_bias[segment] * scale
            # Extra coordinates in an old head start with no contribution to its logits.
            new_attn.in_proj_weight[new.width + padding] = 0
            new_attn.in_proj_bias[new.width + padding] = 0
            new_attn.out_proj.weight[:width].zero_()
            new_attn.out_proj.weight[:width, channels] = old_attn.out_proj.weight
            new_attn.out_proj.bias[:width].copy_(old_attn.out_proj.bias)
            new_dense[0].weight[:2*width].zero_()
            new_dense[0].weight[:2*width, :width].copy_(old_dense[0].weight)
            new_dense[0].bias[:2*width].copy_(old_dense[0].bias)
            new_dense[2].weight[:width].zero_()
            new_dense[2].weight[:width, :2*width].copy_(old_dense[2].weight)
            new_dense[2].bias[:width].copy_(old_dense[2].bias)

class DirectField(nn.Module):
    """XYZ tokens attend before dense layers receive the text condition.

    Fixed sinusoidal coordinate features help resolve thin surfaces; the learned
    operations remain dense layers and attention, with no norm layers.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.register_buffer('frequencies', torch.tensor([1.,2.,4.,8.])*math.pi)
        self.position = nn.Linear(9,config.width)
        self.attention = nn.MultiheadAttention(config.width,config.heads,batch_first=True)
        self.condition = nn.Linear(config.text_dim,config.width)
        self.hidden = nn.ModuleList([nn.Linear(4*config.width,128),nn.Linear(128+config.width,128),
                                     nn.Linear(128+config.width,128)])
        self.output = nn.Linear(128+config.width,4)

    def forward(self, xyz, embedding):
        phase = xyz[...,None]*self.frequencies
        features = torch.cat((xyz[...,None],phase.sin(),phase.cos()),dim=-1)
        tokens = F.gelu(self.position(features))
        update,_ = self.attention(tokens,tokens,tokens,need_weights=False)
        x = (tokens+update).flatten(1)
        condition = torch.tanh(self.condition(embedding))
        for layer in self.hidden:
            x = F.gelu(layer(torch.cat((x,condition),-1)))
        return self.output(torch.cat((x,condition),-1)).sigmoid()


def _field_error_sums(prediction, target):
    opacity_error = prediction[..., 3] - target[..., 3]
    squared = opacity_error.square()
    occupied = target[..., 3] > 0
    color = ((prediction[..., :3] - target[..., :3]).square() * occupied[..., None]).sum()
    return torch.stack((squared.sum(), opacity_error.abs().sum(), (squared * occupied).sum(), color))


def field_loss(prediction, target, *, block_size=None):
    if block_size is not None:
        from torch.utils.checkpoint import checkpoint

        sums = torch.stack([
            checkpoint(_field_error_sums, predicted, reference, use_reentrant=False)
            for predicted, reference in zip(prediction.split(block_size), target.split(block_size))
        ]).sum(0)
        occupied = (target[..., 3] > 0).sum().clamp_min(1)
        return ((sums[0] + 0.1 * sums[1]) / target[..., 3].numel()
                + (sums[2] + sums[3] / 3) / occupied)
    alpha = F.mse_loss(prediction[...,3], target[...,3])+0.1*F.l1_loss(prediction[...,3], target[...,3])
    # Sparse fields: pay equal attention to occupied and empty voxels. RGB is
    # meaningful only where the reference contains material.
    occupied = (target[...,3]>0).to(target.dtype)
    occupied_error = ((prediction[...,3]-target[...,3]).square()*occupied).sum()/occupied.sum().clamp_min(1)
    color = ((prediction[...,:3]-target[...,:3]).square()*occupied[...,None]).sum()/(3*occupied.sum().clamp_min(1))
    return alpha+occupied_error+color


def ray_samples(yaw, pitch, side, steps, device, *, fov=None):
    # Orthonormal camera basis is constructed analytically (no vector scaling helper).
    a,p = math.radians(yaw),math.radians(pitch)
    right = torch.tensor([math.cos(a),0,-math.sin(a)],device=device)
    up = torch.tensor([-math.sin(a)*math.sin(p),math.cos(p),-math.cos(a)*math.sin(p)],device=device)
    forward = torch.tensor([-math.sin(a)*math.cos(p),-math.sin(p),-math.cos(a)*math.cos(p)],device=device)
    axis = (torch.arange(side,device=device)+0.5)*2/side-1
    if fov is None:
        axis = axis * 1.08
    v,u = torch.meshgrid(axis,axis,indexing='ij')
    plane = u.flatten()[:,None]*right+v.flatten()[:,None]*up
    origin = -3 * forward
    if fov is None:
        origin = plane + origin
    else:
        degrees = torch.as_tensor(fov, device=device, dtype=plane.dtype)
        lens = torch.deg2rad(degrees).reshape(-1, 1, 1).mul(0.5).tan()
        forward = F.normalize(forward + plane * lens, dim=-1)
    parallel = forward.abs()<1e-6
    safe = torch.where(parallel,torch.ones_like(forward),forward)
    t0,t1 = (-1-origin)/safe,(1-origin)/safe
    lo,hi = torch.minimum(t0,t1),torch.maximum(t0,t1)
    outside = (parallel & (origin.abs()>1)).any(-1)
    lo = torch.where(parallel,-torch.inf,lo)
    hi = torch.where(parallel,torch.inf,hi)
    entry,end = lo.max(-1).values,hi.min(-1).values
    length = torch.where((end>entry)&~outside,end-entry,0)
    distance = entry[...,None]+(torch.arange(steps,device=device)+0.5)*length[...,None]/steps
    xyz = origin.unsqueeze(-2)+distance[...,None]*forward.unsqueeze(-2)
    return xyz,length/steps


def render_field(field, yaw=ISO[0], pitch=ISO[1], side=24, steps=64, *, return_alpha=False, fov=None,
                 detach_rgb_weights=False, alpha_aware=False):
    """Differentiable trilinear ray integration; density independent of step count."""
    if field.ndim!=5 or len(set(field.shape[1:4]))!=1 or field.shape[-1]!=4 or field.shape[1]<2:
        raise ValueError('Expected cubic [batch,N,N,N,4] field with N >= 2')
    if side<1 or steps<1:
        raise ValueError('Render side and steps must be positive')
    batch,n = field.shape[:2]
    xyz,delta = ray_samples(yaw,pitch,side,steps,field.device,fov=fov)
    # grid_sample D/H/W corresponds to world X/Y/Z: reorder grid coordinates.
    grid = xyz[...,[2,1,0]].reshape(-1,side,side,steps,3).expand(batch,-1,-1,-1,-1)
    if alpha_aware:
        # Interpolate color mass, so empty cells cannot tint a neighboring surface.
        field = torch.cat((field[..., :3] * field[..., 3:], field[..., 3:]), dim=-1)
    values = F.grid_sample(field.permute(0,4,1,2,3),grid,align_corners=True,padding_mode='zeros')
    values = values.permute(0,2,3,4,1).reshape(batch,side*side,steps,4)
    sigma = -torch.log1p(-values[...,3].clamp(0,1-1e-6))/(2/(n-1))
    alpha = -torch.expm1(-sigma*delta.reshape(-1,side*side,1))
    trans = torch.cumprod(torch.cat((torch.ones_like(alpha[...,:1]),1-alpha+1e-10),-1),-1)
    weights = trans[...,:-1]*alpha
    bg = field.new_tensor(BACKGROUND)
    remaining = trans[..., -1]
    rgb_weights = weights.detach() if detach_rgb_weights else weights
    background_weight = remaining.detach() if detach_rgb_weights else remaining
    color = values[..., :3]
    if alpha_aware:
        color = color / values[..., 3:].clamp_min(1e-6)
    rgb = (rgb_weights[...,None]*color).sum(-2)
    image = (rgb+background_weight[..., None]*bg).reshape(batch,side,side,3)
    return (image, 1 - remaining.reshape(batch,side,side)) if return_alpha else image


def six_views(field, side):
    views = [render_field(field,yaw,pitch,side) for _,yaw,pitch in FACES]
    return torch.cat((torch.cat(views[:3],dim=2),torch.cat(views[3:],dim=2)),dim=1)


def save_modules(model, directory):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    for name,stage in model.stages.items():
        torch.save(dict(version=1,stage=name,config=asdict(model.config),state=stage.state_dict()),directory/f'{name}.pt')


def load_module(path, device="cpu"):
    data = torch.load(path,map_location=device,weights_only=True)
    if data['version']!=1 or data['stage'] not in STAGES:
        raise ValueError('Unsupported stage checkpoint')
    config = Config.from_dict(data['config'])
    i = STAGES.index(data['stage'])
    shapes = config.shapes()
    module = DenseAttention(shapes[i],shapes[i+1],config.for_stage(data['stage']),bounded=i<4).to(device)
    module.load_state_dict(data['state'],strict=True)
    return module.eval()
