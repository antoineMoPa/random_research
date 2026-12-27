"""Denoise target latent residuals conditioned on the one-photo surface prior."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .common import train, load, SEED, block, up
from .generator import batches
from .volume import load_depth, Scene
from .codec import codec


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(block(96, 96), block(96, 64))
        self.stem = block(96, 96)
        self.down = nn.Sequential(block(96, 128, 2), block(128, 128))
        self.mid = nn.Sequential(block(128, 192, 2), block(192, 192), block(192, 192), up(192, 128))
        self.decode = nn.Sequential(block(256, 128), up(128, 96))
        self.out = nn.Sequential(block(192, 96), block(96, 64), nn.Conv2d(64, 16, 3, padding=1))

    def forward(self, sample, angle, context):
        phase = angle * torch.arange(1, 9, device=sample.device)[None, :, None, None]
        emb = torch.cat([phase.sin(), phase.cos()], 1).expand(-1, -1, 32, 32)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=sample.is_cuda):
            cond = self.context(context.contiguous(memory_format=torch.channels_last))
            x = self.stem(torch.cat([sample, cond, emb], 1).contiguous(memory_format=torch.channels_last))
            y = self.down(x)
            upsampled = self.decode(torch.cat([self.mid(y), y], 1))
            return self.out(torch.cat([x, upsampled], 1)).float()


class Condition:
    def __init__(self):
        self.scene = load(Scene(), "surfaceplus", expected=18000)
        self.auto = codec()
        self.depth = load_depth()

    @torch.no_grad()
    def __call__(self, rgb, source, target):
        z, out, _, volume = self.scene(rgb, source, target, self.depth)
        base = self.auto.encode(out[:, :3])
        src = self.auto.encode(rgb).repeat_interleave(target.shape[1], 0)
        return base, torch.cat([base, z.float(), src], 1), out, volume


def objective(prior):
    def loss(net, data, i):
        rgb, source, target, truth = batches(data, i + 80000)
        target = target[:, :2]
        truth = truth.reshape(len(rgb), 3, 4, 256, 256)[:, :2].flatten(0, 1)
        base, ctx, _, _ = prior(rgb, source, target)
        x = (prior.auto.encode(truth[:, :3]) - base) * 3
        rng = torch.Generator(device=x.device).manual_seed(SEED + i)
        noise = torch.randn(x.shape, device=x.device, generator=rng)
        angle = torch.rand(len(x), 1, 1, 1, device=x.device, generator=rng) * math.pi / 2
        c, s = angle.cos(), angle.sin()
        v = net(c * x + s * noise, angle, ctx)
        delta = v - (c * noise - s * x)
        mask = F.avg_pool2d(truth[:, 3:], 8)
        weight = 0.2 + mask
        value = (delta.square().mean(1, keepdim=True) * weight).sum() / weight.sum()
        return value, torch.stack([(s * delta).abs().mean(), x.abs().mean()])

    return loss


def sample(net, prior, rgb, source, target, steps=16, temperature=0.65, seed=123):
    base, ctx, out, volume = prior(rgb, source, target)
    rng = torch.Generator(device=base.device).manual_seed(seed)
    noise = torch.randn(base.shape, device=base.device, generator=rng)
    x = noise * temperature
    d = math.pi / (2 * steps)
    for step in reversed(range(1, steps + 1)):
        angle = x.new_full((len(x), 1, 1, 1), step * d)
        v = net(x, angle, ctx)
        x = math.cos(d) * x - math.sin(d) * v
    z = (base + x / 3).clamp(-1, 1)
    images = prior.auto.decode(z)
    return z, images, volume


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.39)
    torch.manual_seed(SEED)
    train("diffusion", Denoiser(), objective(Condition()), 8, 3, 0.00045)
