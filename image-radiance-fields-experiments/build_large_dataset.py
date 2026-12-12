"""Materialize a resumable, compact RGB and voxel dataset from licensed local meshes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import multiprocessing
from pathlib import Path
import re
import tempfile
import time

import numpy as np
import torch

from experiment import (COMPACT_DATASET, COMPACT_FIELD_SIDE, HERE, ISO, NOVEL, ROOT, UNSEEN, composite, load_object,
                        render_mesh, resize_training_field, select_training_rows)
from radiance_cycle.data import object_specs, surface_field

CATALOG = ROOT / 'radiance-fields-experiments/data/radiance_cycle/trellis-assets.json'
SEED = ROOT / 'radiance-fields-experiments/data/95/runs/width164/dataset.pt'
WORK = ROOT / 'data/image-field-catalog'
SIDE = 128
GRID = COMPACT_FIELD_SIDE
SHAPES = {'image': (SIDE, SIDE, 3), 'heldout': (len(NOVEL), SIDE, SIDE, 3),
          'field': (GRID, GRID, GRID, 4)}


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


@lru_cache(maxsize=1)
def seed_data():
    return torch.load(SEED, mmap=True, map_location='cpu', weights_only=False)


def seed_specs():
    data = seed_data()
    names = json.loads((HERE / 'data/000231/recipe.json').read_text())['training_objects']
    lookup = {spec['name']: spec for spec in object_specs(ROOT, data['extra_objects'], data['yaw_degrees'])}
    for row, name in select_training_rows(data['specs'], len(names), names):
        spec = dict(lookup[data['specs'][row]['name']], source_object=name)
        spec['path'] = str(spec['path'].relative_to(ROOT))
        spec['source_sha256'] = digest(ROOT / spec['path'])
        yield spec, row


def snapshot_candidates(base, forbidden):
    used = set(forbidden)
    for spec, row in base:
        fingerprint = spec['source_sha256']
        if fingerprint in used:
            raise ValueError(f'Duplicate or held-out seed mesh {spec["source_object"]}')
        used.add(fingerprint)
        yield spec, row
    for asset in json.loads(CATALOG.read_text())['assets'].values():
        fingerprint = asset['source_sha256']
        if fingerprint in used or not (ROOT / asset['path']).is_file():
            continue
        if 'tomato' in asset['name'].casefold():
            continue
        name = '-'.join(re.findall('[a-z0-9]+', asset['name'].lower()))[:64].strip('-')
        used.add(fingerprint)
        yield dict(asset, source_object=f'{name or "mesh"}-{asset["id"].removeprefix("trellis-")}',
                   upright=None), None


def target_path(work, spec):
    return work / 'rows' / (spec['source_sha256'] + '.pt')


def encode(tensor):
    return torch.as_tensor(tensor).mul(255).round_().clamp_(0, 255).to(torch.uint8)


def sample_digest(row):
    result = hashlib.sha256()
    for key in SHAPES:
        result.update(row[key].contiguous().numpy())
    return result.hexdigest()


def build_row(task):
    work, spec, seed_row = task
    destination = target_path(work, spec)
    if destination.is_file():
        existing = torch.load(destination, map_location='cpu', weights_only=True, mmap=True)
        return spec, sample_digest(existing), None
    path = ROOT / spec['path']
    temporary = destination.with_suffix('.pending')
    try:
        if digest(path) != spec['source_sha256']:
            raise ValueError('source mesh digest differs from catalog')
        obj = load_object(dict(spec, path=path))
        renders = [render_mesh(obj, *view, SIDE) for view in (ISO, *NOVEL)]
        if not all(np.isfinite(rgba).all() and np.count_nonzero(rgba[..., 3] >= .5) >= 8
                   for rgba in renders):
            raise ValueError('empty or invalid reference render')
        if seed_row is None:
            fine = surface_field(obj, 64, samples=100_000, seed=731565)
        else:
            fine = seed_data()['field'][seed_row]
        field = resize_training_field(fine, GRID, True, pool_opacity_fraction=.25)
        if not torch.isfinite(field).all() or not field[..., 3].any():
            raise ValueError('empty or invalid training field')
        fields = [encode(composite(image).astype(np.float32)) for image in renders]
        row = dict(image=fields[0], heldout=torch.stack(fields[1:]), field=encode(field))
        fingerprint = sample_digest(row)
        torch.save(row, temporary)
        temporary.replace(destination)
    except (AttributeError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        if seed_row is not None:
            raise
        return spec, None, str(error)
    finally:
        temporary.unlink(missing_ok=True)
    return spec, fingerprint, None


def publish(work, specs):
    output = work / 'dataset.pt'
    pending = output.with_suffix('.pending')
    try:
        with tempfile.TemporaryDirectory(prefix='pack-', dir=work) as staging:
            maps = {
                key: torch.from_file(str(Path(staging) / key), shared=True,
                                     size=len(specs) * int(np.prod(shape)), dtype=torch.uint8
                                     ).reshape(len(specs), *shape)
                for key, shape in SHAPES.items()
            }
            for index, spec in enumerate(specs):
                row = torch.load(target_path(work, spec), weights_only=True, mmap=True)
                for key, shape in SHAPES.items():
                    if row[key].dtype != torch.uint8 or row[key].shape != shape:
                        raise ValueError(f'Invalid {key} for {spec["source_object"]}')
                    maps[key][index].copy_(row[key])
            torch.save(dict(**maps, format=COMPACT_DATASET, specs=specs, mesh_specs=specs,
                            input_side=SIDE, field_side=GRID), pending)
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    print(f'Published {len(specs)} objects at {output} ({output.stat().st_size:,} bytes)', flush=True)


def worker_init():
    torch.set_num_threads(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=int, default=2001)
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--follow', action='store_true', help='Wait for additional catalog acquisitions')
    args = parser.parse_args()
    if min(args.target, args.workers) < 1:
        parser.error('Target and worker count must be positive')
    args.work = args.work.resolve()
    (args.work / 'rows').mkdir(parents=True, exist_ok=True)
    folder = ROOT / 'pages/3d_games_and_rendering_research/neural-lod/jobines'
    forbidden = {digest(folder / f'{name}.glb') for name in UNSEEN}
    base = list(seed_specs())
    seed_fingerprints = {spec['source_sha256'] for spec, _ in base}
    completed = {}
    samples = {}
    failure_log = args.work / 'rejected.jsonl'
    rejected = {json.loads(line)['source_sha256'] for line in failure_log.read_text().splitlines()} if failure_log.exists() else set()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=worker_init) as pool:
        while len(completed) < args.target:
            work = [(args.work, spec, row) for spec, row in snapshot_candidates(base, forbidden)
                    if spec['source_sha256'] not in completed and spec['source_sha256'] not in rejected]
            if not work:
                if not args.follow:
                    raise SystemExit(f'Built {len(completed)} rows. Need {args.target - len(completed)} more.')
                time.sleep(8)
                continue
            work = work[:args.target - len(completed)]
            for spec, sample, error in pool.map(build_row, work):
                fingerprint = spec['source_sha256']
                if sample in samples:
                    error = f'Identical training targets to {samples[sample]}'
                    if fingerprint in seed_fingerprints:
                        raise ValueError(f'{spec["source_object"]}: {error}')
                if error:
                    with failure_log.open('a') as file:
                        file.write(json.dumps(dict(source_sha256=fingerprint, name=spec['source_object'], error=error)) + '\n')
                    rejected.add(fingerprint)
                    continue
                samples[sample] = spec['source_object']
                completed[fingerprint] = spec
                if len(completed) % 20 == 0 or len(completed) == args.target:
                    print(f'Rendered {len(completed)} / {args.target} unique training objects', flush=True)
    publish(args.work, list(completed.values()))


if __name__ == '__main__':
    main()
