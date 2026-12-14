"""Build 64³ RGBA targets from the source meshes and stream one grid per item."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from torch.utils.data import Dataset

from blocks import CATALOG, ROOT, catalog_entries, load_mesh, rasterize_mesh
from model import SIDE
VOXELS = ROOT / 'data/3d-latents/rgba64-v1'
FILLED_VOXELS = ROOT / 'data/3d-latents/rgba64-filled-v1'


def read_grid(path):
    with np.load(path, allow_pickle=False) as entry:
        rgba = entry['rgba']
    if rgba.shape != (SIDE, SIDE, SIDE, 4) or rgba.dtype != np.uint8 or not rgba[..., 3].any():
        raise ValueError(f'Invalid RGBA voxel grid in {path}')
    return rgba


class VoxelDataset(Dataset):
    def __init__(self, directory, specs, *, sdf=False):
        self.sdf_cache = directory / "sdf-v1" if sdf else None
        self.hashes = [spec['source_sha256'] for spec in specs]
        self.paths = [directory / f'{key}.npz' for key in self.hashes]
        missing = sum(not path.is_file() for path in self.paths)
        if missing:
            raise FileNotFoundError(f'{missing} RGBA grids missing in {directory}. Run dataset.py first.')

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        rgba = read_grid(self.paths[index])
        grid = torch.from_numpy(rgba).permute(3, 0, 1, 2)
        if self.sdf_cache is None:
            return grid
        from sdf import cached_distance

        distance = cached_distance(self.sdf_cache, rgba[..., 3])
        return torch.cat((grid.float() / 255, torch.from_numpy(distance)[None]))


def build_grid(task):
    directory, spec, filled = task
    fingerprint = spec['source_sha256']
    destination = directory / f'{fingerprint}.npz'
    if destination.is_file():
        read_grid(destination)
        if not filled:
            return
        with np.load(destination, allow_pickle=False) as entry:
            return int(entry['filled_count'])
    source = ROOT / spec['path']
    with source.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != fingerprint:
            raise ValueError(f'Source mesh changed: {source}')
    rgba, filled_count = rasterize_mesh(load_mesh(spec), filled=filled)
    metadata = {'filled_count': filled_count} if filled else {}
    with tempfile.NamedTemporaryFile(dir=directory, suffix='.pending', delete=False) as stream:
        pending = Path(stream.name)
        try:
            np.savez_compressed(stream, rgba=rgba, **metadata)
            stream.close()
            pending.replace(destination)
        finally:
            pending.unlink(missing_ok=True)

    return metadata.get('filled_count')


def worker_init():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=CATALOG)
    parser.add_argument('--voxels', type=Path)
    parser.add_argument('--filled', action='store_true', help='Fill enclosed volume and use unshaded material colors')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error('workers and limit must be positive')
    args.voxels = args.voxels or (FILLED_VOXELS if args.filled else VOXELS)
    if args.filled and args.voxels.resolve() == VOXELS.resolve():
        parser.error('filled targets require a separate output directory')
    specs = catalog_entries(args.catalog)[:args.limit]
    args.voxels.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=worker_init) as executor:
        tasks = ((args.voxels, spec, args.filled) for spec in specs)
        failures = []
        filled_meshes = filled_voxels = 0
        # A bad mesh should leave its hash missing and visible without blocking other grids.
        futures = [executor.submit(build_grid, task) for task in tasks]
        for index, (spec, future) in enumerate(zip(specs, futures), 1):
            try:
                count = future.result()
                if count:
                    filled_meshes += 1
                    filled_voxels += count
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as error:
                failures.append(spec['source_sha256'])
                print(f"{spec['source_sha256']}: {error}", file=sys.stderr, flush=True)
            if index % 100 == 0 or index == len(specs):
                print(f'{index - len(failures)}/{index} RGBA grids ready', flush=True)
    if args.filled:
        print(f'Added {filled_voxels:,} interior voxels across {filled_meshes:,}/{len(specs):,} meshes', flush=True)
    if failures:
        raise SystemExit(f'{len(failures)} RGBA grids failed')


if __name__ == '__main__':
    main()
