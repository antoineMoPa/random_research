"""One 32-channel token per voxel. Only the 32 × 32 latent crosses between stages."""
import torch
from torch import nn
from torch.nn import functional as F


class Neighborhood(nn.Module):
    """Normalized positive dot-product attention over overlapping 3 × 3 × 3 neighborhoods."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(32, 2 + 2 + 4)
        self.out = nn.Linear(4, 32)

    def forward(self, tokens):
        batch, x, y, z, _ = tokens.shape
        query, key, value = self.qkv(tokens).split((2, 2, 4), dim=-1)
        query, key = F.softplus(query), F.softplus(key)
        # Sum K_j [V_j, 1] at stride one, then contract with Q_i. The last
        # component is the normalization. No padded position contributes.
        kv = key.unsqueeze(-1) * F.pad(value, (0, 1), value=1.).unsqueeze(-2)
        fields = kv.flatten(-2).movedim(-1, 1)
        mean = F.avg_pool3d(fields.float(), 3, stride=1, padding=1)
        mean = mean.to(value.dtype).movedim(1, -1).reshape(batch, x, y, z, 2, 5)
        sums = (query.unsqueeze(-1) * mean).sum(-2)
        return tokens + self.out(sums[..., :4] / sums[..., 4:].clamp_min(1e-6))


class VoxelAttention(nn.Module):
    channels = 4
    fine_rgba = True

    def __init__(self, latent_dim=1024):
        super().__init__()
        if latent_dim != 1024:
            raise ValueError('Expected 32 global slots of width 32')
        self.code_dim = latent_dim
        axis = torch.linspace(-1, 1, 64)
        xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1)
        angles = (xyz.unsqueeze(-1) * torch.tensor([1., 2., 4., 8.]) * torch.pi).flatten(-2)
        self.register_buffer('position', torch.cat((xyz, angles.sin(), angles.cos()), -1), persistent=False)
        self.xyz = nn.Linear(27, 32)
        self.input = nn.Linear(4, 32)
        self.local = Neighborhood()
        self.slots = nn.Parameter(torch.randn(32, 32))
        self.values = nn.Linear(32, 32)
        self.compress = nn.Sequential(nn.Linear(1024, 1024), nn.LayerNorm(1024))
        self.expand = nn.Linear(1024, 1024)
        self.keys = nn.Linear(32, 32)
        self.output = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 4))
        with torch.no_grad():
            self.output[-1].bias[3].fill_(-3)

    def encode(self, rgba):
        voxels = rgba.movedim(1, -1)
        tokens = self.local(self.input(voxels) + self.xyz(self.position))
        tokens = tokens.flatten(1, 3)
        # Each learned slot can attend to every voxel. Favor occupied points
        # without hiding empty space from the encoder.
        scores = F.linear(tokens, self.slots).transpose(1, 2) * (32 ** -.5)
        scores = scores + 4 * rgba[:, 3].flatten(1).unsqueeze(1).to(scores.dtype)
        pooled = torch.bmm(scores.softmax(-1), self.values(F.silu(tokens)))
        return self.compress(pooled.flatten(1))

    def decode_logits(self, code, *, return_coarse=False):
        slots = self.expand(code).view(-1, 32, 32)
        position = self.xyz(self.position)
        keys = self.keys(slots) + self.slots.to(slots.dtype)
        scores = torch.matmul(position.view(-1, 32), keys.transpose(1, 2)) * (32 ** -.5)
        decoded = torch.bmm(scores.softmax(-1), self.values(slots))
        tokens = self.local(decoded.view(-1, 64, 64, 64, 32) + position)
        logits = self.output(tokens).movedim(-1, 1)
        return (logits, None) if return_coarse else logits

    def decode(self, code):
        return self.decode_logits(code).sigmoid()

    def forward(self, rgba):
        return self.decode(self.encode(rgba))
