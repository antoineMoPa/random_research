"""Build 64³ RGBA shells from the source meshes and stream one grid per item."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from torch.utils.data import Dataset

from model import SIDE

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'data/image-field-native/dataset-4096.pt'
VOXELS = ROOT / 'data/3d-latents/rgba64-v1'
SAMPLES = 240_000
SEED = 731565


def catalog_entries(path):
    specs = torch.load(path, weights_only=True, map_location='cpu')['specs']
    hashes = [spec['source_sha256'] for spec in specs]
    if len(set(hashes)) != len(hashes):
        raise ValueError(f'Duplicate source meshes in {path}')
    # Stable pseudo-random ordering independent of catalog order.
    return sorted(specs, key=lambda spec: hashlib.sha256(
        spec['source_sha256'].encode()).digest())


def read_grid(path):
    with np.load(path, allow_pickle=False) as entry:
        rgba = entry['rgba']
    if rgba.shape != (SIDE, SIDE, SIDE, 4) or rgba.dtype != np.uint8 or not rgba[..., 3].any():
        raise ValueError(f'Invalid RGBA voxel grid in {path}')
    return rgba


class VoxelDataset(Dataset):
    def __init__(self, directory, specs):
        self.hashes = [spec['source_sha256'] for spec in specs]
        self.paths = [directory / f'{key}.npz' for key in self.hashes]
        missing = sum(not path.is_file() for path in self.paths)
        if missing:
            raise FileNotFoundError(f'{missing} RGBA grids missing in {directory}. Run dataset.py first.')

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return torch.from_numpy(read_grid(self.paths[index])).permute(3, 0, 1, 2)


def build_grid(task):
    directory, spec = task
    fingerprint = spec['source_sha256']
    destination = directory / f'{fingerprint}.npz'
    if destination.is_file():
        read_grid(destination)
        return
    source = ROOT / spec['path']
    with source.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != fingerprint:
            raise ValueError(f'Source mesh changed: {source}')
    # Share mesh normalization, material sampling, and shell rasterization with the radiance runs.
    from radiance_cycle.data import surface_field
    from radiance_cycle.mesh import load_object

    field = surface_field(load_object(dict(spec, path=source)), SIDE, samples=SAMPLES, seed=SEED)
    rgba = field.mul(255).round_().clamp_(0, 255).to(torch.uint8).numpy()
    rgba[rgba[..., 3] == 0, :3] = 0
    if not rgba[..., 3].any():
        raise ValueError(f'Empty RGBA grid for {source}')
    with tempfile.NamedTemporaryFile(dir=directory, suffix='.pending', delete=False) as stream:
        pending = Path(stream.name)
        try:
            np.savez_compressed(stream, rgba=rgba)
            stream.close()
            pending.replace(destination)
        finally:
            pending.unlink(missing_ok=True)


def worker_init():
    sys.path.insert(0, str(ROOT / 'radiance-fields-experiments/data'))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=CATALOG)
    parser.add_argument('--voxels', type=Path, default=VOXELS)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error('workers and limit must be positive')
    specs = catalog_entries(args.catalog)[:args.limit]
    args.voxels.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=worker_init) as executor:
        tasks = ((args.voxels, spec) for spec in specs)
        failures = []
        # A bad mesh should leave its hash missing and visible without blocking other grids.
        futures = [executor.submit(build_grid, task) for task in tasks]
        for index, (spec, future) in enumerate(zip(specs, futures), 1):
            try:
                future.result()
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as error:
                failures.append(spec['source_sha256'])
                print(f"{spec['source_sha256']}: {error}", file=sys.stderr, flush=True)
            if index % 100 == 0 or index == len(specs):
                print(f'{index - len(failures)}/{index} RGBA grids ready', flush=True)
    if failures:
        raise SystemExit(f'{len(failures)} RGBA grids failed')


if __name__ == '__main__':
    main()
