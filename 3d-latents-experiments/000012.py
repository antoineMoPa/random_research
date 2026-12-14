"""Measure and soften RGB discontinuities at decoder patch boundaries in 000011."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from blocks import CATALOG, ROOT, build_standard_report, catalog_entries
from dataset import FILLED_VOXELS, read_grid
from experiment import save_json
from image_to_latent import load_pipeline, save_report
from model import PATCH

DATA = ROOT / 'data/3d-latents'
PARENT = DATA / '000011'
OUTPUT = DATA / '000012'


class BlendColorSeams(nn.Module):
    """Distribute a patch-edge color step over nearby voxels, keeping alpha fixed."""

    def forward(self, rgba):
        color, alpha = rgba[:, :3], rgba[:, 3:]
        for axis in (2, 3, 4):
            lines = color.movedim(axis, -1)
            opacity = alpha.movedim(axis, -1)
            edges = torch.arange(PATCH, lines.size(-1), PATCH, device=rgba.device)
            jump = lines[..., edges] - lines[..., edges - 1]
            # Suppress mixing across silhouettes and large material changes.
            agreement = 1 - (opacity[..., edges] - opacity[..., edges - 1]).abs()
            step = jump * agreement / (1 + (jump.abs().mean(1, keepdim=True) / .25).square())
            adjusted = lines.clone()
            for distance, weight in enumerate((.40, .23, .09)):
                adjusted[..., edges - 1 - distance] += weight * step
                adjusted[..., edges + distance] -= weight * step
            color = adjusted.movedim(-1, axis)
        return torch.cat((color.clamp(0, 1), alpha), dim=1)


def color_steps(directory, rows):
    """Mean absolute RGB change on occupied target pairs, in 8-bit units."""
    totals = np.zeros(2)
    counts = np.zeros(2)
    for row in rows:
        name = row['source_sha256'] + '.npz'
        occupied = read_grid(FILLED_VOXELS / name)[..., 3] >= 128
        with np.load(directory / name) as grid:
            rgb = grid['rgba'][..., :3].astype(np.float32)
        for axis in range(3):
            mask = np.moveaxis(occupied, axis, 0)
            valid = mask[1:] & mask[:-1]
            changes = np.abs(np.diff(np.moveaxis(rgb, axis, 0), axis=0)).mean(-1)
            positions = np.arange(1, len(mask)) % PATCH
            for index, offsets in enumerate(((0,), (1, PATCH - 1))):
                pairs = valid & np.isin(positions, offsets)[:, None, None]
                totals[index] += changes[pairs].sum(dtype=np.float64)
                counts[index] += pairs.sum()
    return dict(zip(('boundary', 'adjacent'), totals / counts.clip(min=1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    output = args.output
    if args.report_only:
        print(build_standard_report(output))
        return

    source = PARENT / 'image2voxel'
    recipe = json.loads((source / 'recipe.json').read_text())
    entries = {spec['source_sha256']: spec for spec in catalog_entries(CATALOG)}
    train = [entries[key] for key in recipe['train_mesh_hashes']]
    held_out = [entries[key] for key in recipe['validation_mesh_hashes']]
    frozen = load_pipeline(source / 'checkpoint.pt', PARENT / 'voxel2voxel/checkpoint.pt', args.device)
    pipeline = nn.Sequential(frozen, BlendColorSeams()).eval()
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / 'recipe.json', dict(parent='000011', patch=PATCH, correction='BlendColorSeams'))
    scores = {}
    save_report(pipeline, CATALOG, train, held_out, args.device, output, scores)
    for label, group in scores['image_to_3d'].items():
        for name, directory in [('target', FILLED_VOXELS), ('original', source), ('corrected', output)]:
            group[name] = color_steps(directory, group['objects'])
        print(label, group['original'], group['corrected'], group['foreground_rgb_rmse'])
    save_json(output / 'scores.json', scores)
    print(build_standard_report(output, scores))


if __name__ == '__main__':
    main()
