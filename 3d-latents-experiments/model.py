"""Patch transformer with a single vector shared by the voxel and future image encoders."""
import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_LATENT_DIM = 1024
SIDE = 64
PATCH = 8
GRID = SIDE // PATCH
TOKENS = GRID ** 3
PATCH_VALUES = 4 * PATCH ** 3
SDF_SCALE = 16.0


class VolumeHead(nn.Module):
    """Unpack features at 32³, then predict RGBA jointly across all token boundaries."""

    def __init__(self, width, channels):
        super().__init__()
        self.features = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4**3 * 32))
        self.volume = nn.Sequential(
            nn.Conv3d(32, 32, 3, padding=1), nn.SiLU(),
            nn.Conv3d(32, 16, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),
            nn.Conv3d(16, channels, 3, padding=1),
        )
        with torch.no_grad():
            self.volume[-1].bias[3].fill_(-3)

    def forward(self, tokens):
        batch = tokens.shape[0]
        features = self.features(tokens).reshape(batch, GRID, GRID, GRID, 4, 4, 4, 32)
        grid = features.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(batch, 32, 32, 32, 32)
        return self.volume(grid.permute(0, 4, 1, 2, 3))


class VoxelAutoencoder(nn.Module):
    """Encode RGBA with an optional fifth channel of signed voxel distances."""
    channels = 4

    def __init__(self, width=448, depth=4, latent_dim=DEFAULT_LATENT_DIM, spatial_latent=False, local_dim=0, sdf=False,
                 tie_transformers=False, volume_head=False):
        super().__init__()
        self.channels = 5 if sdf else 4
        self.global_dim = latent_dim
        self.code_dim = latent_dim + 64 * local_dim
        self.local_dim = local_dim
        self.patch_input = nn.Linear(self.channels * PATCH ** 3, width)
        self.encoder_position = nn.Parameter(torch.randn(1, TOKENS, width) * .02)
        self.encoder_blocks = self.blocks(width, depth)
        self.pool_query = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.pool = nn.MultiheadAttention(width, 8, batch_first=True)
        self.to_latent = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim))

        self.from_latent = nn.Linear(latent_dim, 8 * width)
        self.decoder_position = nn.Parameter(torch.randn(1, TOKENS, width) * .02)
        self.expand = nn.MultiheadAttention(width, 8, batch_first=True)
        self.decoder_blocks = self.blocks(width, depth)
        self.patch_output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, self.channels * PATCH ** 3))
        with torch.no_grad():
            self.patch_output[-1].bias[3 * PATCH ** 3:PATCH_VALUES].fill_(-3)
        self.geometry_encoder = nn.Linear(TOKENS * 5, latent_dim) if spatial_latent else None
        self.spatial_decoder = nn.Linear(latent_dim, TOKENS * 12) if spatial_latent else None
        self.spatial_projection = nn.Linear(12, width) if spatial_latent else None

        if local_dim:
            # Each batch item here is a 2³ block of adjacent 8³ patches.
            self.local_position = nn.Parameter(torch.randn(1, 8, 96) * .02)
            self.local_input = nn.Linear(width, 96)
            self.local_encoder = self.blocks(96, 1)
            self.local_compress = nn.Linear(8 * 96, local_dim)
            self.local_expand = nn.Linear(local_dim, 8 * 96)
            self.local_decoder = self.blocks(96, 1)
            self.local_output = nn.Linear(96, width)

        if volume_head:
            self.patch_output = VolumeHead(width, self.channels)
        if tie_transformers:
            self.decoder_blocks = nn.Sequential(*reversed(self.encoder_blocks))

    @staticmethod
    def blocks(width, depth):
        return nn.Sequential(*(nn.TransformerEncoderLayer(
            width, 8, dim_feedforward=4 * width, dropout=0, activation='gelu',
            batch_first=True, norm_first=True,
        ) for _ in range(depth)))

    def encode(self, rgba):
        batch = rgba.shape[0]
        if self.channels == 5:
            rgba = torch.cat((rgba[:, :4], rgba[:, 4:] / SDF_SCALE), dim=1)
        patches = (rgba.reshape(batch, self.channels, GRID, PATCH, GRID, PATCH, GRID, PATCH)
                   .permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(batch, TOKENS, self.channels * PATCH ** 3))
        embedded = self.patch_input(patches)
        tokens = self.encoder_blocks(embedded + self.encoder_position)
        query = self.pool_query.expand(batch, -1, -1)
        pooled, _ = self.pool(query, tokens, tokens, need_weights=False)
        latent = self.to_latent(pooled[:, 0])
        if self.geometry_encoder is not None:
            values = patches.reshape(batch, TOKENS, self.channels, PATCH ** 3)
            alpha = values[:, :, 3:4]
            mean_rgb = (values[:, :, :3] * alpha).sum(-1) / alpha.sum(-1).clamp_min(1)
            stats = torch.cat((mean_rgb, alpha.mean(-1) * 4, alpha.amax(-1)), dim=-1)
            latent = latent + self.geometry_encoder(stats.flatten(1))
        if self.local_dim:
            local = self.local_input(embedded).reshape(batch, 4, 2, 4, 2, 4, 2, 96)
            local = local.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(batch * 64, 8, 96)
            local = self.local_encoder(local + self.local_position)
            codes = self.local_compress(local.flatten(1)).reshape(batch, -1)
            latent = torch.cat((latent, codes), dim=1)
        return latent

    def decode_logits(self, latent, *, return_coarse=False):
        batch = latent.shape[0]
        if self.local_dim:
            codes = latent[:, self.global_dim:].reshape(batch * 64, self.local_dim)
            latent = latent[:, :self.global_dim]
        context = self.from_latent(latent).reshape(batch, 8, -1)
        positions = self.decoder_position.expand(batch, -1, -1)
        decoded, _ = self.expand(positions, context, context, need_weights=False)
        tokens = decoded + positions
        coarse = None
        if self.spatial_decoder is not None:
            spatial = self.spatial_decoder(latent).reshape(batch, TOKENS, 12)
            coarse = spatial[:, :, 0].reshape(batch, GRID, GRID, GRID)
            tokens = tokens + self.spatial_projection(spatial)
        if self.local_dim:
            local = self.local_expand(codes).reshape(batch * 64, 8, 96)
            local = self.local_decoder(local + self.local_position)
            local = local.reshape(batch, 4, 4, 4, 2, 2, 2, 96)
            local = local.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(batch, TOKENS, 96)
            tokens = tokens + self.local_output(local)
        patches = self.patch_output(self.decoder_blocks(tokens))
        if isinstance(self.patch_output, VolumeHead):
            return (patches, coarse) if return_coarse else patches
        logits = (patches.reshape(batch, GRID, GRID, GRID, self.channels, PATCH, PATCH, PATCH)
                .permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(batch, self.channels, SIDE, SIDE, SIDE))
        return (logits, coarse) if return_coarse else logits

    def decode(self, latent):
        logits = self.decode_logits(latent)
        if self.channels == 5:
            return torch.cat((logits[:, :4].sigmoid(), logits[:, 4:] * SDF_SCALE), dim=1)
        return logits.sigmoid()

    def forward(self, rgba):
        return self.decode(self.encode(rgba))


def reconstruction_loss(logits, target, coarse=None, *, coarse_supervision=True, fine_rgba=False):
    if target.size(1) == 5:
        rgba_loss = reconstruction_loss(logits[:, :4], target[:, :4], coarse,
                                        coarse_supervision=coarse_supervision)
        distance_loss = F.l1_loss(logits[:, 4], target[:, 4] / SDF_SCALE)
        return rgba_loss + distance_loss
    alpha = target[:, 3]
    opacity = logits[:, 3]
    axes = (1, 2, 3)
    # Dice gives thin shells weight while BCE penalizes diffuse opacity throughout the grid.
    predicted = opacity.sigmoid()
    intersection = (predicted * alpha).sum(axes)
    dice_error = 1 - 2 * intersection / (predicted + alpha).sum(axes).clamp_min(1)
    opacity_error = F.binary_cross_entropy_with_logits(opacity, alpha, reduction='none')
    opacity_error = (opacity_error * (1 + (8 if coarse is None and not fine_rgba else 3) * alpha)).mean(axes)
    rgb_error = (logits[:, :3].sigmoid() - target[:, :3]).abs().mean(1)
    color = (rgb_error * alpha).sum(axes) / alpha.sum(axes).clamp_min(1)
    if coarse is None and not fine_rgba:
        return (dice_error + opacity_error + color).mean()
    fine_loss = (.25 * dice_error + opacity_error + color).mean()
    if fine_rgba or not coarse_supervision:
        return fine_loss
    coarse_target = F.max_pool3d(alpha[:, None], PATCH)[:, 0]
    coarse_error = F.binary_cross_entropy_with_logits(coarse, coarse_target)
    return fine_loss + .5 * coarse_error
