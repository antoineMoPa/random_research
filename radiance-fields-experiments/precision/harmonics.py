"""Paired local appearance pilot. No geometry updates or per-object optimization."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from compact_cell_detail import load_cell_model
from compact_geometry import SEED, TrainingRows
from compact_local_detail import (
    DETAIL,
    geometry_models,
    image_detail,
    native_projection,
    pattern_field,
    pipeline,
    render_rgba,
)


def basis(camera):
    yaw, pitch = map(math.radians, camera)
    x, y, z = math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)
    # Real spherical harmonics through degree two, normalized to a unit DC term.
    return (
        1.0,
        math.sqrt(3) * y,
        math.sqrt(3) * z,
        math.sqrt(3) * x,
        math.sqrt(15) * x * y,
        math.sqrt(15) * y * z,
        math.sqrt(5) * (3 * z * z - 1) / 2,
        math.sqrt(15) * x * z,
        math.sqrt(15) * (x * x - y * y) / 2,
    )


class Appearance(nn.Module):
    def __init__(self, terms):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv3d(16, 16, 1), nn.SiLU(), nn.Conv3d(16, 3 * terms, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, code, field, camera):
        local = code - F.avg_pool3d(code, 3, 1, 1)
        coefficients = self.layers(torch.cat((code, local), 1)).unflatten(1, (3, -1))
        weights = code.new_tensor(basis(camera))[: coefficients.shape[2]]
        correction = (coefficients * weights[None, None, :, None, None, None]).sum(2)
        correction = 0.25 * correction.tanh() * (code.abs().amax(1, keepdim=True) > 0)
        residual = F.avg_pool3d(F.pad(correction, (1, 1) * 3), 2, 1).movedim(1, -1)
        rgb = (field[..., :3] + residual).clamp(0, 1)
        return torch.cat((rgb, field[..., 3:]), -1)


@torch.no_grad()
def encode(parent, mask, net, images, cams, voxels=None):
    latent = (parent.encode_images(images, cams) if voxels is None else parent.encode(voxels)).half().float()
    base = parent.reconstruct(latent, True, cams[0])
    prior = (
        mask.render(mask.from_parent_latent(latent, parent), cams)
        if (voxels is not None or len(cams) in mask.lift_counts)
        else None
    )
    refined = net.refined_source_mask(base, images, cams, prior)
    pixels = native_projection(base, images, cams, mask=refined, source_weight=0.45)
    features = net.project_features(parent, base, pixels, latent, cams[0], 0)
    code = net.encode_cells(base, features, latent, voxels).half().float()
    return latent, base, code, net.decode_cells(base, latent, code)


def train(steps=800):
    torch.manual_seed(SEED)
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    data = TrainingRows()
    heads = nn.ModuleList([Appearance(n) for n in (1, 9)]).cuda()
    heads[1].layers[0].load_state_dict(heads[0].layers[0].state_dict())
    optimizer = torch.optim.AdamW(heads.parameters(), lr=0.002)
    for step in range(steps):
        images, cams, target = data.batch(1, multiple=step % 2 == 1)
        if step % 3 == 0:
            target = pattern_field(target, SEED + step, checker=step % 4 < 2)
            images = torch.stack(
                [pipeline.render_field(target, *c, side=64, alpha_aware=True) for c in cams], 1
            )
        _, _, code, field = encode(parent, mask, net, images, cams)
        camera = ((step * 137) % 360, (step * 19) % 81 - 40)
        truth = render_rgba(target, camera)
        optimizer.zero_grad(set_to_none=True)
        for model in heads:
            pred = render_rgba(model(code, field, camera), camera)
            _, color, _, detail = image_detail(pred[..., :3], pred[..., 3], truth[..., :3], truth[..., 3])
            (color + 2 * detail).backward()
        optimizer.step()
        if step % 100 == 0:
            print(step, float(color), float(detail), flush=True)
    torch.save(
        dict(
            state=heads.state_dict(),
            steps=steps,
            seed=SEED,
            dataset=data.fields.digest,
            cell=pipeline.training.digest(DETAIL / "cells-image.pt"),
        ),
        DETAIL / "appearance-pilot.pt",
    )


if __name__ == "__main__":
    train()
