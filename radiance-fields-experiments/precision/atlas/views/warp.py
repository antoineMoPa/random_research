"""Use learned reprojection to transfer source texture to synthetic viewpoints."""

import torch
from torch import nn
import torch.nn.functional as F
from .common import BG, SEED, block, up, quality, load, train
from .generator import Generator, batches, project
from ..depth import load_depth


def resize(value, size):
    return F.interpolate(value, size=(size, size), mode="bilinear", align_corners=False)


def correspondences(info):
    """Map expected target surface positions back to the input camera."""
    t = (torch.arange(32, device=info.device) + 0.5) / 16 - 1
    y, x = torch.meshgrid(t, t, indexing="ij")
    rot = info[:, 17:, 0, 0].reshape(-1, 3, 3)
    z = info[:, 16] / info[:, 15].clamp_min(0.02)
    xyz = torch.stack([x.expand_as(z), y.expand_as(z), z], 1)
    return (rot.transpose(1, 2) @ xyz.flatten(2)).reshape_as(xyz)


def sample(img, uv):
    return F.grid_sample(img, uv.movedim(1, -1), align_corners=False)


class Transfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.condition = nn.Sequential(block(45, 96), block(96, 96))
        self.context = nn.Sequential(block(96, 128, 2), block(128, 128), up(128, 64))
        self.low = nn.Sequential(block(160, 96), up(96, 64))
        self.mid = nn.Sequential(block(80, 64), up(64, 32))
        self.fine = nn.Sequential(block(48, 32), nn.Conv2d(32, 32, 3, padding=1), nn.PixelShuffle(2))
        nn.init.zeros_(self.fine[-2].bias)

    def forward(self, prior, depth, rgb, source, target):
        count = target.size(1)
        with torch.no_grad():
            volume, _ = prior.lift(rgb, source, depth)
            info = project(volume, source, target)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=rgb.is_cuda):
                z = prior.head(info.contiguous(memory_format=torch.channels_last)).float().tanh()
                raw = prior.rgb(z).float()
            coord = correspondences(info)
            ranges, dev = depth(rgb.movedim(1, -1), source)
            bg = rgb.new_tensor(BG)[None, :, None, None]
            fg = ((rgb - bg).abs().amax(1, keepdim=True) * 25).clamp_max(1)
            original = torch.cat([rgb, fg], 1).repeat_interleave(count, 0)
            guide = torch.cat(
                [F.avg_pool2d(original, 2), torch.cat([ranges, dev], 1).repeat_interleave(count, 0)], 1
            )
            pos = resize(coord, 128)
            aligned = sample(guide, pos[:, :2])
            features = torch.cat(
                [aligned, pos, aligned[:, 4:5] - pos[:, 2:] * 1.08, F.avg_pool2d(raw, 2).clamp(-8, 8) / 4], 1
            )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=rgb.is_cuda):
            x = self.condition(torch.cat([info, z, coord], 1).contiguous(memory_format=torch.channels_last))
            small = self.low(torch.cat([x, self.context(x)], 1))
            mid = self.mid(torch.cat([small, F.avg_pool2d(features, 2)], 1))
            out = self.fine(torch.cat([mid, features], 1)).float()
        # Predict flow on a smooth grid. Keep sampling at full input resolution.
        flow = resize(F.avg_pool2d(out[:, :2], 4), 256).tanh() * 0.18
        warped = sample(original, resize(coord[:, :2], 256) + flow)
        blend = out[:, 2:3].sigmoid() * warped[:, 3:]
        color = torch.lerp((raw[:, :3] + out[:, 3:6]).sigmoid(), warped[:, :3], blend)
        alpha = (raw[:, 3:] + out[:, 6:7] + out[:, 7:8].tanh() * raw[:, 3:].clamp(-6, 6)).sigmoid()
        return z, torch.cat([torch.lerp(bg, color, alpha), alpha], 1), flow, volume


def texture(images):
    # Local feature energy permits unregistered high-frequency texture.
    rgb = images[:, :3]
    edge = rgb - F.avg_pool2d(rgb, 5, 1, 2)
    return F.avg_pool2d(edge.abs() * images[:, 3:], 16, 8)


def objective(prior, depth):
    def loss(net, data, i):
        rgb, source, target, truth = batches(data, i)
        _, out, flow, _ = net(prior, depth, rgb, source, target)
        err = quality(out, truth)
        local = (texture(out) - texture(truth)).abs().mean() / truth[:, 3:].mean().clamp_min(0.05)
        smooth = flow.diff(dim=2).abs().mean() + flow.diff(dim=3).abs().mean()
        value = err @ err.new_tensor([5.0, 1.4, 1.5]) + 3.0 * local + 0.4 * smooth
        return value, torch.cat([err, local[None], smooth[None]])

    return loss


def prior_model():
    return load(Generator(False), "rgb", expected=18000)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.39)
    torch.manual_seed(SEED)
    train("warp", Transfer(), objective(prior_model(), load_depth()), 5, 4, 0.00045)
