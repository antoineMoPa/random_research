"""Patch transformer with a single vector shared by the voxel and future image encoders."""
import torch
from torch import nn
from torch.nn import functional as F

SIDE = 64
PATCH = 8
GRID = SIDE // PATCH
TOKENS = GRID ** 3
PATCH_VALUES = 4 * PATCH ** 3


class VoxelAutoencoder(nn.Module):
    """Encode B×4×64×64×64 RGBA into B×latent_dim and decode it independently."""

    def __init__(self, width=448, depth=4, latent_dim=256, spatial_latent=False):
        super().__init__()
        self.patch_input = nn.Linear(PATCH_VALUES, width)
        self.encoder_position = nn.Parameter(torch.randn(1, TOKENS, width) * .02)
        self.encoder_blocks = self.blocks(width, depth)
        self.pool_query = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.pool = nn.MultiheadAttention(width, 8, batch_first=True)
        self.to_latent = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim))

        self.from_latent = nn.Linear(latent_dim, 8 * width)
        self.decoder_position = nn.Parameter(torch.randn(1, TOKENS, width) * .02)
        self.expand = nn.MultiheadAttention(width, 8, batch_first=True)
        self.decoder_blocks = self.blocks(width, depth)
        self.patch_output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, PATCH_VALUES))
        with torch.no_grad():
            self.patch_output[-1].bias[3 * PATCH ** 3:].fill_(-3)
        self.geometry_encoder = nn.Linear(TOKENS * 5, latent_dim) if spatial_latent else None
        self.spatial_decoder = nn.Linear(latent_dim, TOKENS * 12) if spatial_latent else None
        self.spatial_projection = nn.Linear(12, width) if spatial_latent else None

    @staticmethod
    def blocks(width, depth):
        return nn.Sequential(*(nn.TransformerEncoderLayer(
            width, 8, dim_feedforward=4 * width, dropout=0, activation='gelu',
            batch_first=True, norm_first=True,
        ) for _ in range(depth)))

    def encode(self, rgba):
        batch = rgba.shape[0]
        patches = (rgba.reshape(batch, 4, GRID, PATCH, GRID, PATCH, GRID, PATCH)
                   .permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(batch, TOKENS, PATCH_VALUES))
        tokens = self.encoder_blocks(self.patch_input(patches) + self.encoder_position)
        query = self.pool_query.expand(batch, -1, -1)
        pooled, _ = self.pool(query, tokens, tokens, need_weights=False)
        latent = self.to_latent(pooled[:, 0])
        if self.geometry_encoder is not None:
            values = patches.reshape(batch, TOKENS, 4, PATCH ** 3)
            alpha = values[:, :, 3:]
            mean_rgb = (values[:, :, :3] * alpha).sum(-1) / alpha.sum(-1).clamp_min(1)
            stats = torch.cat((mean_rgb, alpha.mean(-1) * 4, alpha.amax(-1)), dim=-1)
            latent = latent + self.geometry_encoder(stats.flatten(1))
        return latent

    def decode_logits(self, latent, *, return_coarse=False):
        batch = latent.shape[0]
        context = self.from_latent(latent).reshape(batch, 8, -1)
        positions = self.decoder_position.expand(batch, -1, -1)
        decoded, _ = self.expand(positions, context, context, need_weights=False)
        tokens = decoded + positions
        coarse = None
        if self.spatial_decoder is not None:
            spatial = self.spatial_decoder(latent).reshape(batch, TOKENS, 12)
            coarse = spatial[:, :, 0].reshape(batch, GRID, GRID, GRID)
            tokens = tokens + self.spatial_projection(spatial)
        patches = self.patch_output(self.decoder_blocks(tokens))
        logits = (patches.reshape(batch, GRID, GRID, GRID, 4, PATCH, PATCH, PATCH)
                .permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(batch, 4, SIDE, SIDE, SIDE))
        return (logits, coarse) if return_coarse else logits

    def decode(self, latent):
        return self.decode_logits(latent).sigmoid()

    def forward(self, rgba):
        return self.decode(self.encode(rgba))


def reconstruction_loss(logits, target, coarse=None):
    alpha = target[:, 3]
    opacity = logits[:, 3]
    axes = (1, 2, 3)
    # Dice gives thin shells weight while BCE penalizes diffuse opacity throughout the grid.
    predicted = opacity.sigmoid()
    intersection = (predicted * alpha).sum(axes)
    dice_error = 1 - 2 * intersection / (predicted + alpha).sum(axes).clamp_min(1)
    opacity_error = F.binary_cross_entropy_with_logits(opacity, alpha, reduction='none')
    opacity_error = (opacity_error * (1 + (8 if coarse is None else 3) * alpha)).mean(axes)
    rgb_error = (logits[:, :3].sigmoid() - target[:, :3]).abs().mean(1)
    color = (rgb_error * alpha).sum(axes) / alpha.sum(axes).clamp_min(1)
    if coarse is None:
        return (dice_error + opacity_error + color).mean()
    coarse_target = F.max_pool3d(alpha[:, None], PATCH)[:, 0]
    coarse_error = F.binary_cross_entropy_with_logits(coarse, coarse_target)
    return (.25 * dice_error + opacity_error + color).mean() + .5 * coarse_error
