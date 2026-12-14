"""Mesh, voxel, image, and HTML blocks for building experiment pipelines."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from report import write_report as build_standard_report

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'data/image-field-native/dataset-4096.pt'
SAMPLES = 240_000
SEED = 731565
ISO = (139, 35.26438968)

sys.path.insert(0, str(ROOT / 'radiance-fields-experiments/data'))


def catalog_entries(path):
    specs = torch.load(path, weights_only=True, map_location='cpu')['specs']
    hashes = [spec['source_sha256'] for spec in specs]
    if len(set(hashes)) != len(hashes):
        raise ValueError(f'Duplicate source meshes in {path}')
    # Stable pseudo-random ordering independent of catalog order.
    return sorted(specs, key=lambda spec: hashlib.sha256(
        spec['source_sha256'].encode()).digest())


def load_mesh(spec):
    """Load a catalog mesh in normalized world coordinates."""
    from radiance_cycle.mesh import load_object

    return load_object(dict(spec, path=ROOT / spec['path']))


def get_training_mesh_by_index(index, *, training_hashes, catalog=CATALOG):
    """Load a mesh by its position in an explicit training split."""
    fingerprint = training_hashes[index]
    entries = {spec['source_sha256']: spec for spec in catalog_entries(catalog)}
    return load_mesh(entries[fingerprint])


def fill_volume(rgba):
    from scipy import ndimage

    boundary = rgba[..., 3] > 0
    # Closing bridges small sampling gaps before flood-filling enclosed regions.
    padded = np.pad(boundary, 2)
    sealed = padded | ndimage.binary_closing(padded)
    inside = ndimage.binary_fill_holes(sealed)[2:-2, 2:-2, 2:-2]
    added = inside & ~boundary
    if added.any():
        nearest = ndimage.distance_transform_edt(~boundary, return_distances=False, return_indices=True)
        rgba[added] = rgba[tuple(nearest[:, added])]
    return int(added.sum())


def rasterize_mesh(mesh, *, side=64, filled=True, samples=SAMPLES, seed=SEED):
    """Return quantized XYZ/RGBA and the count of filled voxels."""
    from radiance_cycle.data import surface_field

    field = surface_field(mesh, side, samples=samples, seed=seed, shaded=not filled)
    rgba = field.mul(255).round_().clamp_(0, 255).to(torch.uint8).numpy()
    rgba[rgba[..., 3] == 0, :3] = 0
    if not rgba[..., 3].any():
        raise ValueError('Mesh produced an empty RGBA grid')
    return rgba, fill_volume(rgba) if filled else 0


def mesh2voxel(mesh, *, side=64, filled=True, samples=SAMPLES, seed=SEED):
    """Rasterize a normalized mesh as one float32 C×X×Y×Z tensor in [0, 1]."""
    rgba, _ = rasterize_mesh(mesh, side=side, filled=filled, samples=samples, seed=seed)
    return torch.from_numpy(rgba).permute(3, 0, 1, 2).float() / 255


class MeshToVoxel(nn.Module):
    """CPU preprocessing layer for one mesh. Rasterization is non-differentiable."""

    def __init__(self, *, side=64, filled=True):
        super().__init__()
        self.side = side
        self.filled = filled

    def forward(self, mesh):
        return mesh2voxel(mesh, side=self.side, filled=self.filled)


def mesh2image(mesh, *, camera=ISO, side=128):
    """Render upright RGB in [0, 1] as one C×H×W tensor."""
    from radiance_cycle.core import BACKGROUND
    from radiance_cycle.mesh import render_mesh

    rgba = torch.from_numpy(render_mesh(mesh, *camera, side)).float().flip(0)
    rgb, alpha = rgba[..., :3], rgba[..., 3:]
    return (rgb * alpha + rgba.new_tensor(BACKGROUND) * (1 - alpha)).permute(2, 0, 1)


def voxel2image(voxels, *, camera=ISO, side=128, steps=96, return_alpha=False, alpha_aware=False):
    """Differentiably render B×4×X×Y×Z into upright B×3×H×W RGB.

    When requested, alpha is returned separately as B×H×W.
    """
    from radiance_cycle.core import render_field

    rgb, alpha = render_field(voxels.permute(0, 2, 3, 4, 1), *camera, side=side,
                              steps=steps, return_alpha=True, alpha_aware=alpha_aware)
    image = rgb.flip(1).permute(0, 3, 1, 2)
    return (image, alpha.flip(1)) if return_alpha else image


def voxel2voxel(**options):
    """Train a voxel-to-voxel model and return its checkpoint path."""
    from experiment import voxel2voxel as train

    return train(**options)


def image2voxel(**options):
    """Train an image-to-voxel model using the frozen voxel checkpoint."""
    from image_to_latent import image2voxel as train

    return train(**options)
