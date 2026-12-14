"""Overlapping 3D convolutions and one tied global bottleneck for 000019."""
import torch
from torch import nn
from torch.nn import functional as F


class ConvVoxel(nn.Module):
    channels = 4
    fine_rgba = True

    def __init__(self, latent_dim=1024):
        super().__init__()
        self.code_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Conv3d(4, 24, 5, stride=2, padding=2), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv3d(24, 48, 3, stride=2, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv3d(48, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv3d(64, 96, 3, stride=2, padding=1), nn.GroupNorm(8, 96), nn.SiLU(),
            nn.Conv3d(96, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),
            nn.Conv3d(128, 192, 3, stride=2, padding=1), nn.GroupNorm(8, 192), nn.SiLU(),
        )
        self.to_latent = nn.Linear(192 * 4**3, latent_dim)
        self.norm = nn.LayerNorm(latent_dim)
        self.decode_bias = nn.Parameter(torch.zeros(192 * 4**3))
        self.rgb_bias = nn.Linear(latent_dim, 3)
        self.decoder = nn.Sequential(
            nn.Conv3d(192, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),
            nn.Conv3d(128, 96, 3, padding=1), nn.GroupNorm(8, 96), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),
            nn.Conv3d(96, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv3d(64, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),
            nn.Conv3d(48, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv3d(24, 16, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),
            nn.Conv3d(16, 4, 3, padding=1),
        )
        with torch.no_grad():
            self.decoder[-1].bias[3].fill_(-3)

    def encode(self, rgba):
        features = self.encoder(rgba.contiguous(memory_format=torch.channels_last_3d))
        return self.norm(self.to_latent(features.flatten(1)))

    def decode_logits(self, code, *, return_coarse=False):
        # Both directions train the same weight matrix. Only the global code crosses over.
        features = F.linear(code, self.to_latent.weight.T, self.decode_bias)
        volume = features.view(-1, 192, 4, 4, 4).contiguous(memory_format=torch.channels_last_3d)
        logits = self.decoder(volume)
        # Global material color plus spatial variation, both decoded from the same code.
        bias = F.pad(self.rgb_bias(code), (0, 1))
        logits = logits + bias[:, :, None, None, None]
        return (logits, None) if return_coarse else logits

    def decode(self, code):
        return self.decode_logits(code).sigmoid()

    def forward(self, rgba):
        return self.decode(self.encode(rgba))
