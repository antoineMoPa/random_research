#!/usr/bin/env python3
"""Convert downloaded USD meshes into sparse, world-space occupancy grids."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from pxr import Usd, UsdGeom
from scipy.ndimage import binary_fill_holes
from scipy.spatial import cKDTree
import trimesh

from download_sand3d import ROOT, file_hash, local_path, write_json
from sand3d_materials import mesh_surface_attributes, linear_rgb_to_srgb
from sand3d_metadata import training_text, text_input_hash

FORMAT_VERSION = 2


def read_mesh(path):
    stage = Usd.Stage.Open(str(path), load=Usd.Stage.LoadAll)
    if stage is None:
        raise ValueError(f'Cannot open USD stage: {path}')
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    vertices, faces, colors, color_sources = [], [], [], []
    material_cache, appearance_warnings = {}, set()
    count = 0
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if mesh.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        if not len(counts):
            continue
        if np.any(counts != 3):
            raise ValueError(f'Expected published triangulated meshes: {prim.GetPath()}')
        if len(indices) != len(counts) * 3 or np.any(indices < 0) or np.any(indices >= len(points)):
            raise ValueError(f'Invalid face indices: {prim.GetPath()}')
        face_ids = np.arange(len(counts))
        if mesh.GetHoleIndicesAttr().Get():
            keep = np.ones(len(counts), dtype=bool)
            keep[np.asarray(mesh.GetHoleIndicesAttr().Get(), dtype=int)] = False
            triangles = indices.reshape(-1, 3)[keep]
            face_ids = face_ids[keep]
        else:
            triangles = indices.reshape(-1, 3)
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
        world = points @ matrix[:3, :3] + matrix[3, :3]
        if not len(triangles):
            continue
        rgba, provenance, warnings = mesh_surface_attributes(mesh, triangles, face_ids, material_cache)
        # Split face corners so material boundaries and face-varying colors stay sharp.
        expanded = world[triangles].reshape(-1, 3)
        vertices.append(expanded)
        faces.append(np.arange(len(expanded)).reshape(-1, 3) + count)
        colors.append(rgba.reshape(-1, 4))
        color_sources.append(provenance.reshape(-1))
        appearance_warnings.update(warnings)
        count += len(expanded)
    if not faces:
        raise ValueError('USD stage has no visible triangle meshes')
    result = trimesh.Trimesh(np.concatenate(vertices), np.concatenate(faces), process=False)
    result.remove_unreferenced_vertices()
    result.metadata['rgba_linear'] = np.concatenate(colors)
    result.metadata['color_source'] = np.concatenate(color_sources)
    result.metadata['appearance_warnings'] = sorted(appearance_warnings)
    default = stage.GetDefaultPrim()
    roots = [p for p in stage.GetPseudoRoot().GetChildren() if p.IsA(UsdGeom.Xform)]
    result.metadata['scene_label'] = str(default.GetName()) if default else str(roots[0].GetName()) if roots else ''
    if not np.isfinite(result.vertices).all() or result.extents.max() <= 0:
        raise ValueError('Mesh has non-finite or degenerate bounds')
    return result, UsdGeom.GetStageMetersPerUnit(stage), str(UsdGeom.GetStageUpAxis(stage))


def voxel_grid(mesh, resolution, solid):
    origin = mesh.bounds[0].copy()
    pitch = float(mesh.extents.max() / (resolution - 1))
    rgba = mesh.metadata.get('rgba_linear', np.tile([.18, .18, .18, 1], (len(mesh.vertices), 1)))
    sources = mesh.metadata.get('color_source', np.zeros(len(mesh.vertices)))
    samples, _ = trimesh.remesh.subdivide_to_size(
        np.column_stack((mesh.vertices - origin, rgba, sources)), mesh.faces,
        max_edge=pitch / 2, max_iter=12)
    lattice = np.rint(samples[:, :3] / pitch).astype(np.int32)
    indices, inverse = np.unique(lattice, axis=0, return_inverse=True)
    distances = np.sum((samples[:, :3] - lattice * pitch) ** 2, axis=1)
    order = np.lexsort((distances, inverse))
    chosen = order[np.r_[True, np.diff(inverse[order]) != 0]]
    surface_rgba = samples[chosen, 3:7]
    surface_sources = np.rint(samples[chosen, 7]).astype(np.uint8)
    shape = indices.max(axis=0) + 1
    if np.any(indices < 0) or np.any(shape > resolution):
        raise ValueError('Voxel indices exceeded the requested grid')
    surface_indices = indices
    surface_mask = np.ones(len(indices), dtype=bool)
    if solid:
        occupied = np.zeros(tuple(shape), dtype=bool)
        occupied[tuple(indices.T)] = True
        indices = np.argwhere(binary_fill_holes(occupied)).astype(np.int32)
        _, nearest = cKDTree(surface_indices).query(indices)
        surface_mask = occupied[tuple(indices.T)]
        surface_rgba = surface_rgba[nearest]
        surface_sources = surface_sources[nearest]
    transform = np.eye(4)
    transform[:3, :3] *= pitch
    transform[:3, 3] = origin
    rgb = np.rint(linear_rgb_to_srgb(surface_rgba[:, :3]) * 255).astype(np.uint8)
    alpha = np.rint(np.clip(surface_rgba[:, 3], 0, 1) * 255).astype(np.uint8)
    return dict(indices=indices, shape=shape, pitch=np.array(pitch),
                origin=origin, grid_to_world=transform, rgb=rgb, alpha=alpha,
                color_source=surface_sources, surface_mask=surface_mask)


def convert(job):
    root, row, resolution, solid = job
    source = local_path(root, row['path'])
    output = root / 'voxels' / source.parent.name / (source.stem + '.npz')
    try:
        if file_hash(source) != row['usda_sha256']:
            raise ValueError('Source SHA-256 differs from download manifest')
        if output.exists():
            with np.load(output, allow_pickle=False) as old:
                if (int(old['format_version']) == FORMAT_VERSION
                    and str(old['source_sha256']) == row['usda_sha256']
                    and int(old['resolution']) == resolution and bool(old['solid']) == solid
                    and str(old['text_input_hash']) == text_input_hash(row)):
                    return dict(path=row['path'], status='cached', voxels=len(old['indices']))
        mesh, meters_per_unit, up_axis = read_mesh(source)
        bounds = mesh.bounds.copy()
        grid = voxel_grid(mesh, resolution, solid)
        text = training_text(row, mesh.metadata['scene_label'])
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix('.npz.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **grid, source_bounds=bounds,
                                meters_per_unit=meters_per_unit, up_axis=up_axis,
                                source_sha256=row['usda_sha256'], source_path=row['path'],
                                resolution=resolution, solid=solid, format_version=FORMAT_VERSION,
                                scene_label=mesh.metadata['scene_label'], **text,
                                text_input_hash=text_input_hash(row),
                                appearance_warnings=json.dumps(mesh.metadata['appearance_warnings']),
                                color_space='sRGB', color_method='nearest_subdivided_surface_sample')
        temporary.replace(output)
        return dict(path=row['path'], status='generated', voxels=len(grid['indices']))
    except Exception as error:
        return dict(path=row['path'], status='failed', error=str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--resolution', type=int, default=128, help='Maximum cells on the longest axis (default: 128)')
    parser.add_argument('--solid', action='store_true', help='Fill enclosed cavities; open surfaces stay open')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if not 8 <= args.resolution <= 256 or args.workers < 1:
        parser.error('Resolution must be 8..256; workers must be positive')
    selection = json.loads((args.data_dir / 'manifest.json').read_text())
    jobs = [(args.data_dir, row, args.resolution, args.solid) for row in selection['assets']]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, result in enumerate(executor.map(convert, jobs), 1):
            results.append(result)
            print(f'[{index}/{len(jobs)}] {result}', flush=True)
    write_json(args.data_dir / 'voxel-report.json', dict(resolution=args.resolution, solid=args.solid, results=results))
    failures = sum(item['status'] == 'failed' for item in results)
    print(f'{len(results) - failures}/{len(results)} voxel grids ready; {failures} failed')
    from export_sand3d_training import export_training
    export_training(args.data_dir)
    return bool(failures)


if __name__ == '__main__':
    sys.exit(main())
