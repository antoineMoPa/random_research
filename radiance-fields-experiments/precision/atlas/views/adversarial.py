"""Texture fine-tuning. A patch critic is used during training only."""

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm
from .common import SEED, train, load, quality
from .warp import Transfer, prior_model, load_depth, texture
from .generator import batches


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        channels = [3, 32, 48, 80, 128]
        self.blocks = nn.ModuleList(
            nn.Sequential(spectral_norm(nn.Conv2d(a, b, 4, 2, 1)), nn.LeakyReLU(0.2))
            for a, b in zip(channels, channels[1:])
        )
        self.output = spectral_norm(nn.Conv2d(128, 1, 3, padding=1))

    def forward(self, image):
        feats = []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=image.is_cuda):
            x = (image * 2 - 1).contiguous(memory_format=torch.channels_last)
            for layer in self.blocks:
                x = layer(x)
                feats.append(x)
            return self.output(x).float(), feats


class Objective:
    def __init__(self, prior, depth):
        self.prior = prior
        self.depth = depth
        self.critic = Critic().cuda()
        self.opt = torch.optim.AdamW(self.critic.parameters(), lr=0.00018, betas=(0.0, 0.95))

    def snapshot(self):
        return self.critic.state_dict(), self.opt.state_dict()

    def restore(self, state):
        self.critic.load_state_dict(state[0])
        self.opt.load_state_dict(state[1])

    def __call__(self, net, data, i):
        rgb, source, target, truth = batches(data, i + 15000)
        _, out, flow, _ = net(self.prior, self.depth, rgb, source, target)
        return self.score(out, truth, i)

    def score(self, out, truth, i):
        err = quality(out, truth)
        local = (texture(out) - texture(truth)).abs().mean() / truth[:, 3:].mean().clamp_min(0.05)
        critic = self.critic
        # Apply identical color/blur perturbations to real and fake. Do not expose
        # alpha to the critic, which could otherwise just classify antialiasing.
        rng = torch.Generator(device=out.device).manual_seed(SEED + i)

        def rand(c):
            return torch.rand(len(out), c, 1, 1, device=out.device, generator=rng)

        blur = rand(1) * 0.7
        gain = 0.8 + 0.4 * rand(1)
        tint = 0.08 * (rand(3) - 0.5)

        def augment(x):
            y = x[:, :3]
            y = torch.lerp(y, F.avg_pool2d(y, 3, 1, 1), blur)
            return (gain * y + tint).clamp(0, 1)

        fake, real = augment(out), augment(truth)
        self.opt.zero_grad(set_to_none=True)
        critic.train().requires_grad_(True)
        logits, _ = critic(torch.cat([real, fake.detach()]))
        a, b = logits.chunk(2)
        weight = 0.2 + F.avg_pool2d(truth[:, 3:] + out[:, 3:].detach(), 16)
        weight = weight / weight.mean()
        disc = ((F.relu(1 - a) + F.relu(1 + b)) * weight).mean()
        disc.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0, error_if_nonfinite=True)
        self.opt.step()
        critic.eval().requires_grad_(False)
        scores, features = critic(torch.cat([real, fake]))
        gen = -(scores.chunk(2)[1] * weight).mean()
        feature = out.new_zeros(())
        for x in features:
            p, q = x.float().chunk(2)
            feature = feature + (p - q).abs().mean() / p.detach().abs().mean().clamp_min(0.015)
        scale = min(1.0, (i + 1) / 600)
        value = err @ err.new_tensor([4.0, 1.35, 1.0]) + local * 2.5 + 0.045 * feature + scale * 0.085 * gen
        return value, torch.cat([err, local[None], disc.detach()[None], gen[None]])


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.39)
    torch.manual_seed(SEED)
    model = load(Transfer(), "warp", expected=15000).train().requires_grad_(True)
    train("warpgan", model, Objective(prior_model(), load_depth()), 4, 4, 0.00015)
