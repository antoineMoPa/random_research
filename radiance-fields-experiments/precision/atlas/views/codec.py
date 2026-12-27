"""A spatial autoencoder for target images. Encoder sees RGB only."""

import torch
from torch import nn
from .common import block, up, render, quality, train, load, tensors, SEED, BG


class Codec(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.PixelUnshuffle(2), block(16, 32), block(32, 48, 2), block(48, 64, 2), nn.Conv2d(64, 16, 1)
        )
        self.decoder = nn.Sequential(
            block(16, 64), up(64, 48), up(48, 32), nn.Conv2d(32, 16, 3, padding=1), nn.PixelShuffle(2)
        )

    def encode(self, rgb):
        centered = rgb - rgb.new_tensor(BG)[None, :, None, None]
        mask = (centered.abs().amax(1, keepdim=True) * 25).clamp_max(1)
        x = torch.cat([centered * 2, mask], 1).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            z = self.encoder(x)
        return z.float().tanh()

    def decode(self, z):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            raw = self.decoder(z.contiguous(memory_format=torch.channels_last))
        return render(raw.float())


def loss(model, data, i):
    target = tensors(data)[0].flatten(0, 1)
    z = model.encode(target[:, :3])
    gen = torch.Generator(device=z.device).manual_seed(SEED + i)
    noise = torch.randn(z.shape, generator=gen, device=z.device)
    pred = model.decode(z + 0.025 * noise)
    err = quality(pred, target)
    mae = (pred - target).abs().mean()
    return err @ err.new_tensor([3.0, 1.0, 2.5]) + mae + 0.002 * z.square().mean(), err


def codec(device="cuda"):
    return load(Codec(), "codec", device, 12000)


if __name__ == "__main__":
    torch.manual_seed(SEED)
    train("codec", Codec(), loss, 4, 4, 0.0013)
