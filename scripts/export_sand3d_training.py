#!/usr/bin/env python3
"""Export paired colored-voxel training records with text and source provenance."""
import argparse
import json
from pathlib import Path

import numpy as np

from download_sand3d import ROOT, local_path, write_json
from sand3d_materials import ColorSource
from sand3d_selection import color_statistics, selection_policy


def export_training(root):
    selection = json.loads((root / 'manifest.json').read_text())
    records, excluded = [], []
    for row in selection['assets']:
        source = local_path(root, row['path'])
        voxel = root / 'voxels' / source.parent.name / (source.stem + '.npz')
        if not voxel.exists():
            continue
        with np.load(voxel, allow_pickle=False) as grid:
            if 'rgb' not in grid or 'description' not in grid:
                raise ValueError(f'Grid needs color/text upgrade; rerun voxelize_sand3d.py: {voxel}')
            if str(grid['source_sha256']) != row['usda_sha256']:
                raise ValueError(f'Outdated voxel grid: {voxel}')
            indices = grid['indices']
            if indices.ndim != 2 or indices.shape[1] != 3 or not len(indices):
                raise ValueError(f'Invalid voxel coordinates: {voxel}')
            if np.any(indices < 0) or np.any(indices >= grid['shape']):
                raise ValueError(f'Voxel coordinates outside grid shape: {voxel}')
            statistics = color_statistics(grid['rgb'], grid['alpha'], grid['color_source'], grid['surface_mask'])
            if not statistics['accepted']:
                excluded.append(dict(id=row['id'], **statistics))
                continue
            rgb, alpha = grid['rgb'], grid['alpha']
            if rgb.shape != (len(indices), 3) or alpha.shape != (len(indices),):
                raise ValueError(f'Color arrays differ from occupancy: {voxel}')
            known = np.isin(grid['color_source'], [ColorSource.MATERIAL, ColorSource.DISPLAY_COLOR])
            text = {key: str(grid[key]) for key in ('title', 'title_source', 'description', 'description_source', 'text_quality')}
            text['has_source_description'] = bool(grid['has_source_description'])
            color_counts = {kind.name.lower(): int(np.sum(grid['color_source'] == kind)) for kind in ColorSource}
            records.append(dict(
                id=row['id'], dataset=source.parent.name, family=row['family'],
                prompt=row.get('prompt'), subject=row.get('subject'),
                attribution=row.get('attribution'), license=row['license'], source_license=row.get('source_license'),
                source_url=f"https://huggingface.co/datasets/{row['repo']}/blob/{row['revision']}/{row['usda_path']}",
                count=len(indices), shape=grid['shape'].tolist(),
                origin=grid['origin'].tolist(), pitch=float(grid['pitch']),
                meters_per_unit=float(grid['meters_per_unit']), up_axis=str(grid['up_axis']),
                resolution=int(grid['resolution']), solid=bool(grid['solid']),
                source_sha256=row['usda_sha256'], **text,
                color_space='sRGB', color_coverage=float(known.mean()), color_sources=color_counts,
                chromatic_fraction=statistics['chromatic_fraction'],
                appearance_warnings=json.loads(str(grid['appearance_warnings'])),
                voxel_format_version=int(grid['format_version']),
                npz_path=voxel.relative_to(root).as_posix(), source_path=row['path'],
                caption=text['description'], caption_source=text['description_source'],
                color_method=str(grid['color_method']), scene_label=str(grid['scene_label'])))
    write_json(root / 'selection-report.json', dict(policy=selection_policy(), accepted=len(records), excluded=excluded))
    temporary = root / 'training.jsonl.tmp'
    temporary.write_text(''.join(json.dumps(record) + '\n' for record in records))
    temporary.replace(root / 'training.jsonl')
    print(f'Training records: {len(records)}/{len(selection["assets"])} assets in {root / "training.jsonl"}')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    export_training(parser.parse_args().data_dir)


if __name__ == '__main__':
    main()
