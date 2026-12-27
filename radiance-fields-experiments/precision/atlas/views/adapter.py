"""Condition the Atlas-128 surface refiner on predicted spatial codes without decoding them."""

import argparse
import torch
from torch import nn
import torch.nn.functional as F
from ..correction import Correction, residuals, compact, expand_children, load_correction
from ..scenes import basis
from ..native import objective
from precision.scaleup import frozen
from ..train_appearance import surface_loss
from ..inclination import OneView
from ..hybrid import load_hybrid
from ..depth import load_depth
from .common import load, train
from .generator import Generator
from .panel import angles
from . import SEED
from precision.viewer import Model


class Adapter(nn.Module):
    def __init__(self, channels=16):
        super().__init__()
        self.refine = Correction()
        self.planes = nn.Sequential(nn.Conv2d(channels, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 12, 1))
        self.project = nn.Sequential(nn.Conv3d(16, 24, 1), nn.SiLU(), nn.Conv3d(24, 16, 1))
        self.inject = nn.Conv3d(32, 48, 1, bias=False)
        nn.init.zeros_(self.inject.weight)
        t = torch.linspace(-1, 1, 64)
        self.register_buffer(
            "xyz", torch.stack(torch.meshgrid(t, t, t, indexing="ij")).view(3, -1), persistent=False
        )

    def lift(self, z, targets):
        rot = basis(z.new_tensor(targets))
        pos = rot @ self.xyz
        grid = (pos[:, :2] / 1.08).transpose(1, 2).unsqueeze(2)
        planes = self.planes(z)
        sample = F.grid_sample(planes.float(), grid, align_corners=False).squeeze(-1)
        direction = rot[:, 2, :, None].expand(-1, -1, 64**3)
        lifted = torch.cat([sample, pos[:, 2:], direction], 1).reshape(len(z), 16, 64, 64, 64)
        per_view = self.project(lifted.contiguous(memory_format=torch.channels_last_3d))
        return self.inject(torch.cat([per_view.mean(0), per_view.amax(0)], 0)[None])

    def forward(self, base, rgb, camera, z, targets, volume=None, generated=None):
        m = self.refine
        evidence = residuals(base, rgb, [camera])
        if generated is not None:
            synthetic = residuals(base, generated, targets)
        logit = torch.logit(base[..., 3:].clamp(1e-7, 1 - 1.0e-7))
        inputs = torch.cat([base.movedim(-1, 1), logit.movedim(-1, 1).clamp(-9, 9) / 6, evidence], 1)

        def merge(a, b):
            return torch.cat([a, F.interpolate(b, scale_factor=2, mode="nearest")], 1)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=base.is_cuda):
            hidden = m.encode[0](compact(inputs).contiguous(memory_format=torch.channels_last_3d))
            if z is not None:
                hidden = hidden + self.lift(z, targets)
            if volume is not None:
                hidden = hidden + self.transform(volume, camera)
            if generated is not None:
                hidden = hidden + self.aux(
                    compact(synthetic).contiguous(memory_format=torch.channels_last_3d)
                )
            first = m.encode[1:](hidden)
            mid = m.mid(first)
            contextual = m.decode(merge(mid, m.deep(mid)))
            high = expand_children(m.high(merge(first, contextual)))
            joined = torch.cat([inputs.to(high.dtype), high], 1).contiguous(
                memory_format=torch.channels_last_3d
            )
            result = m.voxel(joined).float().movedim(1, -1)
        opacity = (logit + result[..., 3:4].clamp(-9, 9)).sigmoid()
        gain = result[..., 4:].tanh()
        features = evidence.movedim(1, -1)
        color = base[..., :3] + 0.2 * result[..., :3].tanh()
        color = color + (gain[..., :3] * features[..., 7:10] + gain[..., 3:] * features[..., 4:7]) / 3
        if generated is not None:
            adjustment = self.tint(
                torch.cat([synthetic, evidence, high.float()], 1).contiguous(
                    memory_format=torch.channels_last_3d
                )
            )
            tint = adjustment.movedim(1, -1).tanh()
            projection = synthetic.movedim(1, -1)
            color = color + (tint[..., :3] * projection[..., 4:7] + tint[..., 3:] * projection[..., 7:10]) / 3
        return torch.cat([color.clamp(0, 1), opacity], -1)


def virtual(generator, depth, rgb, camera):
    targets = angles(camera)
    z = generator(rgb.movedim(-1, 1), rgb.new_tensor([camera]), rgb.new_tensor([targets]), depth)[0]
    return z, targets


def run(limit):
    torch.cuda.set_per_process_memory_fraction(0.40)
    torch.manual_seed(SEED)
    model = Model("cuda")
    net = Adapter()
    net.refine.load_state_dict(load_correction("one.pt", "cpu")[0].state_dict())
    shape, done = load_hybrid("native.pt")
    assert done == 6000
    generator = load(Generator(True), "latent", expected=18000)
    depth = load_depth()
    source = OneView()

    def loss(net, batch, i):
        rgb, cams, target, novel, reference = source.sample(batch[0], i + 30000)
        with torch.no_grad():
            coarse, maps = frozen(model, rgb, cams)
            raw = shape(coarse, rgb, cams, maps)
            z, targets = virtual(generator, depth, rgb, cams[0])
        if i % 10 == 0:
            z = None
        elif i % 10 == 1:
            z, targets = z[:2], targets[:2]
        field = net(raw, rgb, cams[0], z, targets)
        value, terms = objective(field, target, novel, reference, i)
        return value + 0.44 * surface_loss(field, target), terms

    train("adapter", net, loss, 1, 1, 0.00032, read=list, limit=limit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    run(p.parse_args().limit)
