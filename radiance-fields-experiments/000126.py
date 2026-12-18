"""Full-resolution image/voxel attention with 124's Fourier coordinates."""

from importlib import import_module

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

previous = import_module('000124')
pipeline = previous.pipeline

NUMBER = 126
SIDE = 64
WIDTH = 64
HEADS = 4
MIXER_WIDTH = 8192


def positions(rank):
    axis = previous.axis_features()
    axes = [
        axis.reshape(*([1] * i), SIDE, *([1] * (rank - i - 1)), -1)
        .expand(*([SIDE] * rank), -1)
        for i in range(rank)
    ]
    return torch.cat(axes, dim=-1).reshape(SIDE**rank, -1)


def attend(query, key, value):
    def heads(tensor):
        return tensor.unflatten(-1, (HEADS, WIDTH // HEADS)).transpose(1, 2)

    query, key, value = map(heads, (query, key, value))
    if query.is_cuda:
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            output = F.scaled_dot_product_attention(query, key, value)
    else:
        output = F.scaled_dot_product_attention(query, key, value)
    return output.transpose(1, 2).flatten(-2)


class FullResolutionReadout(nn.Module):
    def __init__(self, rank, channels, latent_dim):
        super().__init__()
        convolution = nn.Conv2d if rank == 2 else nn.Conv3d
        self.local = nn.Sequential(
            convolution(channels, 8, 3, padding=1),  # Full 64² or 64³ grid
            nn.GELU(),
            convolution(8, 8, 3, padding=1),
            nn.GELU(),
        )
        coordinates = positions(rank)
        self.register_buffer('coordinates', coordinates, persistent=False)
        self.key = nn.Linear(channels + 8, WIDTH)
        self.value = nn.Linear(channels + 8, WIDTH)
        self.key_position = nn.Linear(coordinates.shape[-1], WIDTH, bias=False)
        self.value_position = nn.Linear(coordinates.shape[-1], WIDTH, bias=False)
        self.queries = nn.Parameter(torch.randn(latent_dim // WIDTH, WIDTH) * .2)

    def forward(self, value):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=value.is_cuda):
            local = self.local(value.movedim(-1, 1)).movedim(1, -1)
            tokens = torch.cat((value.to(local.dtype), local), dim=-1).flatten(1, -2)
            key = self.key(tokens) + self.key_position(self.coordinates)
            content = self.value(tokens) + self.value_position(self.coordinates)
            query = self.queries.to(key.dtype).expand(value.shape[0], -1, -1)
            return (query + attend(query, key, content)).flatten(1).float()


def encoder(rank, channels, latent_dim):
    return nn.Sequential(
        FullResolutionReadout(rank, channels, latent_dim),
        nn.Linear(latent_dim, MIXER_WIDTH),
        nn.GELU(),
        nn.Linear(MIXER_WIDTH, latent_dim),
        nn.LayerNorm(latent_dim),
    )


class FullResolutionDecoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.register_buffer('coordinates', positions(3), persistent=False)
        self.mixer = nn.Sequential(
            nn.Linear(latent_dim, MIXER_WIDTH),
            nn.GELU(),
            nn.Linear(MIXER_WIDTH, latent_dim),
        )
        self.query = nn.Sequential(nn.Linear(30, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.key = nn.Linear(WIDTH, WIDTH)
        self.value = nn.Linear(WIDTH, WIDTH)
        self.rgba = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 4))
        with torch.no_grad():
            self.rgba[-1].bias[3] = -4

    def forward(self, code):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=code.is_cuda):
            tokens = (code + self.mixer(code)).reshape(code.shape[0], -1, WIDTH)
            query = self.query(self.coordinates).expand(code.shape[0], -1, -1)
            features = query + attend(query, self.key(tokens), self.value(tokens))
            return self.rgba(features).float().sigmoid().reshape(-1, SIDE, SIDE, SIDE, 4)


class SpatialAttentionFields(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        if latent_dim % WIDTH:
            raise ValueError('Latent dimension must be divisible by the token width')
        self.field_encoder = encoder(3, 4, latent_dim)
        self.image_encoder = encoder(2, 3, latent_dim)
        self.decoder = FullResolutionDecoder(latent_dim)

    def encode(self, field):
        return self.field_encoder(field)

    def image_code(self, image):
        return self.image_encoder(image - image.new_tensor(pipeline.BACKGROUND))

    def decode(self, code):
        return self.decoder(code)


if __name__ == '__main__':
    pipeline.main(number=NUMBER, model_factory=SpatialAttentionFields, encoder_kind='full_resolution_attention')
