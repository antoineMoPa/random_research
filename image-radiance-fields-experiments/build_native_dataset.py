"""Build native 256-pixel views and opacity targets from the licensed mesh catalog."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from build_large_dataset import WORK as BASE_WORK
from build_large_dataset import digest, encode, snapshot_candidates, worker_init
from experiment import ISO, MAX_FIELD_SIDE, NATIVE_DATASET, NOVEL, ROOT, UNSEEN, composite, load_object
from experiment import MONOCHROME_GRAY, render_mesh
from radiance_cycle.data import surface_field

WORK = ROOT / 'data/image-field-native'
INPUT_SIDE = 256


def pooled_opacity(opacity, side):
    volume = opacity[None, None]
    coverage = F.adaptive_avg_pool3d(volume, side)
    spacing = (opacity.shape[-1] - 1) / (side - 1)
    pooled = -torch.expm1(torch.log1p(-coverage.clamp(max=1 - 1e-6)) * spacing)
    sampled = F.interpolate(volume, size=side, mode='trilinear', align_corners=True)
    return sampled.lerp(pooled, .25)[0, 0]


def render_row(task):
    work, spec, retained = task
    fingerprint = spec['source_sha256']
    destination = work / 'rows' / f'{fingerprint}.npz'
    if destination.is_file():
        return spec, None
    pending = destination.with_suffix('.pending')
    try:
        mesh_path = ROOT / spec['path']
        if digest(mesh_path) != fingerprint:
            raise ValueError('Mesh bytes differ from the catalog')
        obj = load_object(dict(spec, path=mesh_path))
        views = [render_mesh(obj, *camera, INPUT_SIDE) for camera in (ISO, *NOVEL)]
        if not all(np.isfinite(view).all() and (view[..., 3] >= .5).sum() >= 8 for view in views):
            raise ValueError('Missing foreground in reference render')
        image, *heldout = (encode(composite(view).astype(np.float32)).numpy() for view in views)
        opacity = surface_field(obj, MAX_FIELD_SIDE, samples=240_000, seed=731565, opacity_only=True)
        fine = {'field64': encode(pooled_opacity(opacity, 64)).numpy(), 'field128': encode(opacity).numpy()}
        if not all(values.any() for values in fine.values()):
            raise ValueError('Empty occupancy target')
        if retained:
            base = torch.load(BASE_WORK / 'rows' / f'{fingerprint}.pt', mmap=True, weights_only=True)
            coarse = base['field'].numpy()
        else:
            alpha = pooled_opacity(opacity, 32)
            gray = torch.full_like(alpha, MONOCHROME_GRAY)
            coarse = encode(torch.stack((gray, gray, gray, alpha), dim=-1)).numpy()
        checksum = hashlib.sha256()
        for array in (image, *heldout, fine['field128']):
            checksum.update(np.ascontiguousarray(array))
        with pending.open('wb') as stream:
            np.savez_compressed(stream, image=image, heldout=np.stack(heldout), field32=coarse,
                                checksum=np.array(checksum.hexdigest()), **fine)
        pending.replace(destination)
    except (AttributeError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        if retained:
            raise
        return spec, str(error)
    finally:
        pending.unlink(missing_ok=True)
    return spec, None


def publish(work, specs, count):
    dataset = work / f'dataset-{count}.pt'
    rows = [f'rows/{spec["source_sha256"]}.npz' for spec in specs]
    pending = dataset.with_suffix('.pending')
    torch.save(dict(format=NATIVE_DATASET, specs=specs, mesh_specs=specs, rows=rows,
                    input_side=INPUT_SIDE, field_side=MAX_FIELD_SIDE), pending)
    pending.replace(dataset)
    print(f'Published {count} objects at {dataset}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=int, choices=(2001, 4096), default=2001)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    work = WORK
    (work / 'rows').mkdir(parents=True, exist_ok=True)
    base = torch.load(BASE_WORK / 'dataset.pt', map_location='cpu', mmap=True, weights_only=False)
    seed = [(spec, True) for spec in base['mesh_specs']]
    if len(seed) != 2001:
        parser.error('The ordered 2,001-object baseline is required')
    folder = ROOT / 'pages/3d_games_and_rendering_research/neural-lod/jobines'
    forbidden = {digest(folder / f'{name}.glb') for name in UNSEEN}
    checked = set()
    seen = set()
    complete = []
    rejects = work / 'rejected.jsonl'
    if rejects.exists():
        checked.update(json.loads(line)['hash'] for line in rejects.read_text().splitlines())
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=worker_init) as executor:
        while len(complete) < args.target:
            tasks = [(work, spec, bool(retained)) for spec, retained in snapshot_candidates(seed, forbidden)
                     if spec['source_sha256'] not in checked]
            if not tasks:
                time.sleep(8)
                continue
            tasks = tasks[:args.target - len(complete)]
            for spec, error in executor.map(render_row, tasks):
                fingerprint = spec['source_sha256']
                checked.add(fingerprint)
                if not error:
                    with np.load(work / 'rows' / f'{fingerprint}.npz', allow_pickle=False) as row:
                        checksum = row['checksum'].item()
                    if checksum in seen and len(complete) >= len(seed):
                        error = 'Duplicate native training payload'
                if error:
                    with rejects.open('a') as stream:
                        stream.write(json.dumps(dict(hash=fingerprint, error=error)) + '\n')
                    continue
                seen.add(checksum)
                complete.append(spec)
                if len(complete) % 50 == 0:
                    print(f'Prepared {len(complete)} / {args.target} native objects', flush=True)
                if len(complete) in (2001, 4096):
                    publish(work, complete, len(complete))


if __name__ == '__main__':
    main()
