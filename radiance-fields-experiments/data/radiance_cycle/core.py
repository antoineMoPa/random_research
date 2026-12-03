"""Fixed-shape, supervised modules. No hidden lookup of object identity at inference.

Field layout: [batch, X, Y, Z, (R,G,B,alpha_ref)]. alpha_ref is opacity
across one grid spacing h=2/(N-1); sigma=-log(1-alpha_ref)/h.
This is a view-independent emission/absorption field, not an SDF.
Image layout: NHWC RGB, already composited on BACKGROUND.
Six views: -X,+X,-Y,+Y,-Z,+Z, arranged row-major in a 2x3 grid.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import math
import torch
from torch import nn
from torch.nn import functional as F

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

    def __post_init__(self):
        if min(self.text_dim,self.tokens,self.width,self.heads,self.blocks)<1:
            raise ValueError('Model dimensions must be positive')
        if min(self.image_side,self.field_side)<2:
            raise ValueError('Image and field sides must be at least 2')
        if self.width%self.heads:
            raise ValueError('width must be divisible by heads')

    def shapes(self):
        s, n = self.image_side, self.field_side
        return ((self.text_dim,), (s,s,3), (2*s,3*s,3), (n,n,n,4), (s,s,3), (self.text_dim,))

class DenseAttention(nn.Module):
    """Dense patch maps, global attention, residual dense layers; no norm layers."""
    def __init__(self, input_shape, output_shape, config, bounded=True):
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
        y = self.output(x).flatten(1)[:,:math.prod(self.output_shape)]
        if self.bounded:
            y = y.sigmoid()
        return y.reshape(-1,*self.output_shape)

class Cycle(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        shapes = config.shapes()
        self.stages = nn.ModuleDict({name:DenseAttention(a,b,config,bounded=i<4)
            for i,(name,a,b) in enumerate(zip(STAGES,shapes,shapes[1:]))})

    def run(self, value, start="text_to_image", end="image_to_text"):
        """Run any contiguous subset, e.g. field -> image -> embedding."""
        first,last = STAGES.index(start),STAGES.index(end)
        if first>last:
            raise ValueError('end must follow start')
        for name in STAGES[first:last+1]:
            value = self.stages[name](value)
        return value

    def forward(self, text):
        outputs = {}
        for name in STAGES:
            text = self.stages[name](text)
            outputs[name] = text
        return outputs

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


def field_loss(prediction, target):
    alpha = F.mse_loss(prediction[...,3], target[...,3])+0.1*F.l1_loss(prediction[...,3], target[...,3])
    # Sparse fields: pay equal attention to occupied and empty voxels. RGB is
    # meaningful only where the reference contains material.
    occupied = (target[...,3]>0).to(target.dtype)
    occupied_error = ((prediction[...,3]-target[...,3]).square()*occupied).sum()/occupied.sum().clamp_min(1)
    color = ((prediction[...,:3]-target[...,:3]).square()*occupied[...,None]).sum()/(3*occupied.sum().clamp_min(1))
    return alpha+occupied_error+color


def ray_samples(yaw, pitch, side, steps, device):
    # Orthonormal camera basis is constructed analytically (no vector scaling helper).
    a,p = math.radians(yaw),math.radians(pitch)
    right = torch.tensor([math.cos(a),0,-math.sin(a)],device=device)
    up = torch.tensor([-math.sin(a)*math.sin(p),math.cos(p),-math.cos(a)*math.sin(p)],device=device)
    forward = torch.tensor([-math.sin(a)*math.cos(p),-math.sin(p),-math.cos(a)*math.cos(p)],device=device)
    axis = ((torch.arange(side,device=device)+0.5)*2/side-1)*1.08
    v,u = torch.meshgrid(axis,axis,indexing='ij')
    origin = u.flatten()[:,None]*right+v.flatten()[:,None]*up-3*forward
    parallel = forward.abs()<1e-6
    safe = torch.where(parallel,torch.ones_like(forward),forward)
    t0,t1 = (-1-origin)/safe,(1-origin)/safe
    lo,hi = torch.minimum(t0,t1),torch.maximum(t0,t1)
    outside = (parallel & (origin.abs()>1)).any(-1)
    lo = torch.where(parallel,-torch.inf,lo)
    hi = torch.where(parallel,torch.inf,hi)
    entry,end = lo.max(-1).values,hi.min(-1).values
    length = torch.where((end>entry)&~outside,end-entry,0)
    distance = entry[:,None]+(torch.arange(steps,device=device)+0.5)[None,:]*length[:,None]/steps
    xyz = origin[:,None,:]+distance[...,None]*forward
    return xyz,length/steps


def render_field(field, yaw=ISO[0], pitch=ISO[1], side=24, steps=64):
    """Differentiable trilinear ray integration; density independent of step count."""
    if field.ndim!=5 or len(set(field.shape[1:4]))!=1 or field.shape[-1]!=4 or field.shape[1]<2:
        raise ValueError('Expected cubic [batch,N,N,N,4] field with N >= 2')
    if side<1 or steps<1:
        raise ValueError('Render side and steps must be positive')
    batch,n = field.shape[:2]
    xyz,delta = ray_samples(yaw,pitch,side,steps,field.device)
    # grid_sample D/H/W corresponds to world X/Y/Z: reorder grid coordinates.
    grid = xyz[...,[2,1,0]].reshape(1,side,side,steps,3).expand(batch,-1,-1,-1,-1)
    values = F.grid_sample(field.permute(0,4,1,2,3),grid,align_corners=True,padding_mode='zeros')
    values = values.permute(0,2,3,4,1).reshape(batch,side*side,steps,4)
    sigma = -torch.log1p(-values[...,3].clamp(0,1-1e-6))/(2/(n-1))
    alpha = -torch.expm1(-sigma*delta[None,:,None])
    trans = torch.cumprod(torch.cat((torch.ones_like(alpha[...,:1]),1-alpha+1e-10),-1),-1)
    weights = trans[...,:-1]*alpha
    rgb = (weights[...,None]*values[...,:3]).sum(-2)
    bg = field.new_tensor(BACKGROUND)
    return (rgb+trans[...,-1,None]*bg).reshape(batch,side,side,3)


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
    config = Config(**data['config'])
    i = STAGES.index(data['stage'])
    shapes = config.shapes()
    module = DenseAttention(shapes[i],shapes[i+1],config,bounded=i<4).to(device)
    module.load_state_dict(data['state'],strict=True)
    return module.eval()
