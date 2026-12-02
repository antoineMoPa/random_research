#!/usr/bin/env python3
"""Keep chromatic source-colored assets, optionally finding more under a 3 GB cap."""
import argparse
import json
from pathlib import Path

import numpy as np

from download_sand3d import MAX_BYTES, ROOT, SELECTION, SOURCES, discover, download, file_hash, local_path, write_json
from sand3d_materials import linear_rgb_to_srgb
from sand3d_selection import color_statistics, selection_policy
from voxelize_sand3d import read_mesh

COLOR_DATASETS = ('objaverse', 'articraft', 'simready', 'nature')


def archive_excluded_outputs(root, accepted):
    allowed = {'voxels': set()}
    for row in accepted:
        source = Path(row['path'])
        base = Path(source.parent.name) / source.stem
        allowed['voxels'].add(base.as_posix()+'.npz')
    archived = []
    for folder, pattern in (('voxels', '*.npz'),):
        for path in (root/folder).rglob(pattern):
            relative = path.relative_to(root/folder)
            if relative.as_posix() in allowed[folder]:
                continue
            target = root/'excluded'/folder/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            version = 1
            while target.exists():
                target = target.with_name(f'{path.stem}.archive-{version}{path.suffix}')
                version += 1
            path.replace(target)
            archived.append(target.relative_to(root).as_posix())
    return archived


def inspect_color(root, row):
    source = local_path(root, row['path'])
    grid_path = root / 'voxels' / source.parent.name / (source.stem + '.npz')
    if grid_path.exists():
        with np.load(grid_path, allow_pickle=False) as grid:
            if 'surface_mask' in grid and str(grid['source_sha256']) == row['usda_sha256']:
                return color_statistics(grid['rgb'], grid['alpha'], grid['color_source'], grid['surface_mask'])
    mesh, _, _ = read_mesh(source)
    rgba = mesh.metadata['rgba_linear']
    rgb = np.rint(linear_rgb_to_srgb(rgba[:, :3]) * 255).astype(np.uint8)
    # Corners are split per triangle, so area/3 assigns surface area to each corner.
    weights = np.repeat(mesh.area_faces / 3, 3)
    return color_statistics(rgb, rgba[:, 3], mesh.metadata['color_source'], weights=weights)


def curate(root, manifest_path, max_assets, budget, find_more=False, sources=COLOR_DATASETS, candidate_rows=100):
    selection = json.loads((root / 'manifest.json').read_text())
    archive = root / 'selection-before-color-filter.json'
    if not archive.exists():
        write_json(archive, selection)
    report_path = root / 'curation-report.json'
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    rejected = {r['id']: r for r in report.get('rejected', [])} if report.get('policy') == selection_policy() else {}
    accepted = []
    for row in selection['assets']:
        if file_hash(local_path(root, row['path'])) != row['usda_sha256']:
            raise ValueError(f'Unexpected source hash: {row["id"]}')
        statistics = inspect_color(root, row)
        if statistics['accepted'] and len(accepted) < max_assets:
            accepted.append(dict(row, color_selection=statistics))
            rejected.pop(row['id'], None)
        elif not statistics['accepted']:
            rejected[row['id']] = dict(id=row['id'], source_sha256=row['usda_sha256'], **statistics)
    revisions = dict(selection.get('revisions', {}))

    def checkpoint():
        result = dict(selection, assets=accepted, source_bytes=sum(r['usda_bytes'] for r in accepted),
                      revisions=revisions, selection_policy=selection_policy())
        write_json(root / 'manifest.json', result)
        write_json(manifest_path, result)
        write_json(report_path, dict(policy=selection_policy(), accepted=len(accepted), rejected=list(rejected.values()),
                                     archived_outputs=report.get('archived_outputs', [])))

    if not accepted and not find_more:
        raise ValueError('No chromatic assets found; current manifest left unchanged')
    checkpoint()
    print(f'Existing selection: {len(accepted)} colored assets; {len(rejected)} excluded', flush=True)
    if find_more and len(accepted) < max_assets:
        candidates = discover(selection.get('seed', 42), candidate_rows * len(sources), budget,
                              sources=sources, candidate_rows=candidate_rows)
        write_json(root / 'candidate-selection.json', candidates)
        revisions.update(candidates['revisions'])
        used = sum(p.stat().st_size for p in (root / 'sources').rglob('*') if p.is_file())
        seen = {r['id'] for r in accepted}
        for row in candidates['assets']:
            if len(accepted) >= max_assets:
                break
            if row['id'] in seen or (row['id'] in rejected and rejected[row['id']].get('source_sha256') == row['usda_sha256']):
                continue
            source = local_path(root, row['path'])
            if not source.exists() and used + row['usda_bytes'] > budget:
                continue
            used = download(dict(assets=[row]), root, budget, write_manifest=False)
            try:
                statistics = inspect_color(root, row)
            except (ValueError, RuntimeError) as error:
                statistics = dict(accepted=False, reason='appearance_inspection_error', error=str(error))
            seen.add(row['id'])
            if statistics['accepted']:
                accepted.append(dict(row, color_selection=statistics))
                print(f'Accepted {len(accepted)}/{max_assets}: {row["id"]}', flush=True)
            else:
                rejected[row['id']] = dict(id=row['id'], source_sha256=row['usda_sha256'], **statistics)
                print(f'Excluded {row["id"]}: {statistics["reason"]}', flush=True)
            checkpoint()
    checkpoint()
    archived = archive_excluded_outputs(root, accepted)
    if archived:
        current_report = json.loads(report_path.read_text())
        current_report['archived_outputs'].extend(archived)
        write_json(report_path, current_report)
    print(f'Done: {len(accepted)} colored assets, {len(rejected)} excluded; run voxelize_sand3d.py to refresh training records', flush=True)
    return accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--manifest', type=Path, default=SELECTION)
    parser.add_argument('--discover', action='store_true')
    parser.add_argument('--max-assets', type=int, default=200)
    parser.add_argument('--max-bytes', type=int, default=MAX_BYTES)
    parser.add_argument('--candidate-rows', type=int, default=100)
    parser.add_argument('--sources', nargs='+', choices=SOURCES, default=COLOR_DATASETS)
    args = parser.parse_args()
    if not 0 < args.max_bytes <= MAX_BYTES or args.max_assets < 1 or args.candidate_rows < 1:
        parser.error('Use a source budget of 1..3,000,000,000 bytes and positive counts')
    curate(args.data_dir, args.manifest, args.max_assets, args.max_bytes,
           args.discover, args.sources, args.candidate_rows)


if __name__ == '__main__':
    main()
