"""Local residual denoisers shared across camera tiles and voxel coordinates."""
import torch
from torch import nn
from torch.nn import functional as F


RADII = (1, 4)


class FieldPatchAttention(nn.Module):
    """Decode a coarse 4³ query grid from scene tokens into a voxel-logit residual."""

    def __init__(self, width, token_width=32, channels=4):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(64, width) * .02)
        self.attend = nn.MultiheadAttention(width, 4, kdim=token_width, vdim=token_width, batch_first=True)
        self.decode = nn.Sequential(nn.Conv3d(width, width, 1), nn.GELU(),
                                    nn.Conv3d(width, channels, 3, padding=1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, tokens, side):
        queries = self.queries.unsqueeze(0).expand(len(tokens), -1, -1)
        values, _ = self.attend(queries, tokens, tokens, need_weights=False)
        voxels = values.transpose(1, 2).reshape(len(tokens), -1, 4, 4, 4)
        return F.interpolate(self.decode(voxels), size=side, mode='trilinear', align_corners=True)


class ResidualDenoiser(nn.Module):
    def __init__(self, channels, width, *, atlas=False):
        super().__init__()
        self.atlas = atlas
        self.input = nn.Linear(channels * (len(RADII) + 1), width)
        self.hidden = nn.Linear(width, width)
        self.output = nn.Linear(width, channels)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @torch.no_grad()
    def load_narrower(self, state):
        """Keep the inherited path identical and initialize new channels quietly."""
        width = state['input.bias'].numel()
        if width > self.input.out_features:
            raise ValueError('The denoiser hidden width cannot shrink')
        self.input.weight[:width].copy_(state['input.weight'])
        self.input.bias[:width].copy_(state['input.bias'])
        self.hidden.weight[:width].zero_()
        self.hidden.weight[:width, :width].copy_(state['hidden.weight'])
        self.hidden.bias[:width].copy_(state['hidden.bias'])
        self.output.weight.zero_()
        self.output.weight[:, :width].copy_(state['output.weight'])
        self.output.bias.copy_(state['output.bias'])

    @staticmethod
    def neighborhood(value, radius):
        neighbors = []
        for axis in range(1, value.ndim - 1):
            indices = torch.arange(value.shape[axis], device=value.device)
            neighbors.append(value.index_select(axis, (indices - radius).clamp_min(0)))
            neighbors.append(value.index_select(axis, (indices + radius).clamp_max(value.shape[axis] - 1)))
        return sum(neighbors) / len(neighbors)

    def forward(self, value):
        if self.atlas:
            batch, height, _, channels = value.shape
            side = height // 2
            value = value.reshape(batch, 2, side, 3, side, channels).transpose(2, 3)
            value = value.reshape(batch * 6, side, side, channels)
        features = torch.cat([value, *(self.neighborhood(value, radius) for radius in RADII)], dim=-1)
        residual = self.output(self.hidden(self.input(features).relu()).relu())
        result = (value + residual).clamp(0, 1)
        if self.atlas:
            result = result.reshape(batch, 2, 3, side, side, channels).transpose(2, 3)
            result = result.reshape(batch, 2 * side, 3 * side, channels)
        return result
