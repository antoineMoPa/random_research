"""Cache independent random XYZ, unsigned triangle distance and closest-point RGBA."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os

import igl
import numpy as np
import trimesh

from blocks import ROOT, CATALOG, catalog_entries, load_mesh
from radiance_cycle.mesh import surface_colors

CACHE = ROOT / 'data/3d-latents/000015/samples'
N_INPUT, N_QUERY, N_TEST = 2048, 4096, 1024


def query(obj, xyz):
    mesh = obj['mesh']
    squared, faces, closest = igl.point_mesh_squared_distance(xyz, mesh.vertices, mesh.faces)
    if (faces < 0).any():
        raise ValueError('No nearest triangle')
    triangles = mesh.triangles[faces]
    with np.errstate(invalid="ignore", divide="ignore"):
        bary = trimesh.triangles.points_to_barycentric(triangles, closest)
    # Degenerate triangles still have a distance. Interpolate color along their longest edge.
    bad = ~np.isfinite(bary).all(1) | (bary.min(1) < -1e-4)
    for row in np.flatnonzero(bad):
        tri = triangles[row]
        edge = np.roll(tri, -1, axis=0) - tri
        length2 = (edge ** 2).sum(1)
        j = length2.argmax()
        t = np.clip((closest[row] - tri[j]) @ edge[j] / max(length2[j], 1e-30), 0, 1)
        bary[row] = 0
        bary[row, j], bary[row, (j + 1) % 3] = 1 - t, t
    rgba = surface_colors(obj, faces, bary)
    values = np.column_stack((xyz, np.sqrt(squared), rgba.clip(0, 1))).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Non-finite triangle target')
    return values


def cache(spec):
    key = spec['source_sha256']
    path = CACHE / (key + '.npy')
    if path.exists():
        return
    with (ROOT / spec['path']).open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != key:
            raise ValueError(spec['path'])
    obj = load_mesh(spec)
    rng = np.random.default_rng(int(key[:16], 16))
    # Last N_TEST rows are independent uniform queries, excluded from both training pools.
    n = (N_INPUT + N_QUERY) // 2
    near, _ = trimesh.sample.sample_surface(obj['mesh'], n, seed=rng)
    near += rng.normal(0, .04, near.shape)
    uniform = rng.uniform(-1, 1, (n + N_TEST, 3))
    xyz = np.concatenate([np.stack([uniform[:n], near], axis=1).reshape(-1, 3), uniform[n:]])
    values = query(obj, xyz)
    tmp = path.with_suffix(f'.{os.getpid()}.npy')
    np.save(tmp, values)
    tmp.replace(path)


def prepare(specs):
    CACHE.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(2) as pool:
        for i, _ in enumerate(pool.map(cache, specs), 1):
            if i % 100 == 0 or i == len(specs):
                print(i, 'meshes ready', flush=True)


if __name__ == '__main__':
    prepare(catalog_entries(CATALOG))
