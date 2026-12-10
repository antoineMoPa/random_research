"""Pixel-aligned conditioning for a voxel field in the input camera frame."""
import math

import torch
from torch import nn
from torch.nn import functional as F


YAW, PITCH = 139, 35.26438968
IMAGE_FEATURES, FIELD_WIDTH, FIELD_SIDE = 12, 24, 32
PRIOR_SIDE, PRIOR_INPUT, PRIOR_WIDTH = 16, 8, 192


def camera_axes():
    a, b = math.radians(YAW), math.radians(PITCH)
    sa, ca, sb, cb = math.sin(a), math.cos(a), math.sin(b), math.cos(b)
    return ((ca, 0, -sa), (-sa * sb, cb, -ca * sb), (sa * cb, sb, ca * cb))


class ImageField(nn.Module):
    def __init__(self, field_side, *, direct=False):
        super().__init__()
        self.field_side = field_side
        self.direct = direct
        self.side = min(FIELD_SIDE, field_side)
        self.encode = nn.Sequential(nn.Conv2d(3, IMAGE_FEATURES, 3, padding=1), nn.ReLU(),
                                    nn.Conv2d(IMAGE_FEATURES, IMAGE_FEATURES, 3, padding=1), nn.ReLU())
        self.surface = nn.Conv2d(IMAGE_FEATURES, 2, 1)
        self.refine = nn.Sequential(nn.Linear(3 + IMAGE_FEATURES + 2 + 4 + 2, FIELD_WIDTH), nn.ReLU(),
                                    nn.Linear(FIELD_WIDTH, FIELD_WIDTH), nn.ReLU(), nn.Linear(FIELD_WIDTH, 4))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)
        if direct:
            self.prior = nn.Sequential(nn.Linear(IMAGE_FEATURES * PRIOR_INPUT ** 2, PRIOR_WIDTH), nn.ReLU(),
                                       nn.Linear(PRIOR_WIDTH, PRIOR_SIDE ** 3 * 4))
            with torch.no_grad():
                self.prior[-1].bias[3::4].fill_(-3.5)
        axis = torch.linspace(-1, 1, self.side)
        coords = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
        view = coords @ torch.tensor(camera_axes()).T
        self.register_buffer('projection', (view[:, :2] / 1.08).reshape(1, 1, -1, 2), persistent=False)
        self.register_buffer('depth', view[:, 2:3] / math.sqrt(3), persistent=False)

    def forward(self, image, base=None, *, with_surface=False):
        rgb = image.permute(0, 3, 1, 2)
        features = self.encode(rgb)
        surface = self.surface(features)
        depth, opacity = surface[:, :1].tanh(), surface[:, 1:].sigmoid()
        planes = torch.cat((rgb, features, depth, opacity), dim=1)
        projected = F.grid_sample(planes, self.projection.expand(len(image), -1, -1, -1),
                                  align_corners=False, padding_mode='border')[:, :, 0].transpose(1, 2)
        if self.direct:
            pooled = F.adaptive_avg_pool2d(features, PRIOR_INPUT).flatten(1)
            prior = self.prior(pooled).sigmoid().reshape(len(image), PRIOR_SIDE, PRIOR_SIDE, PRIOR_SIDE, 4)
            base = F.interpolate(prior.permute(0, 4, 1, 2, 3), size=(self.field_side,) * 3,
                                 mode='trilinear', align_corners=True).permute(0, 2, 3, 4, 1)
        low = F.interpolate(base.permute(0, 4, 1, 2, 3), size=(self.side,) * 3,
                            mode='trilinear', align_corners=True).flatten(2).transpose(1, 2)
        z = self.depth.expand(len(image), -1, -1)
        offset = z - projected[..., -2:-1]
        residual = self.refine(torch.cat((projected, low, z, offset), -1))
        residual = residual.transpose(1, 2).reshape(len(image), 4, self.side, self.side, self.side)
        delta = F.interpolate(residual, size=(self.field_side,) * 3, mode='trilinear', align_corners=True)
        field = (base + delta.permute(0, 2, 3, 4, 1)).clamp(0, 1)
        return (field, depth[:, 0], opacity[:, 0]) if with_surface else field
