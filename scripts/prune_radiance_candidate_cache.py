"""Remove only unused, restorable TRELLIS candidate downloads."""
import argparse
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'radiance-fields-experiments/data'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=int, required=True)
    parser.add_argument('--pending', type=int, required=True)
    args = parser.parse_args()
    parent = json.loads((DATA / str(args.parent) / 'provenance.json').read_text())
    notebook = json.loads((ROOT / f'radiance-fields-experiments/{args.pending:06}.ipynb').read_text())
    pending = set(re.findall(r'trellis-[a-f0-9]{32}', ''.join(notebook['cells'][0]['source'])))
    if not pending:
        raise ValueError('The pending experiment has no pinned TRELLIS IDs')
    keep = set(parent['extra_objects']) | pending
    catalog = json.loads((DATA / 'radiance_cycle/trellis-assets.json').read_text())['assets']
    if not keep.intersection(catalog) or not pending.issubset(catalog):
        raise ValueError('The pending IDs do not match the catalog')
    freed = count = 0
    for key, asset in catalog.items():
        path = ROOT / asset['path']
        if key not in keep and path.is_file() and not path.is_symlink():
            if path.parent != ROOT / 'data/trellis-500k':
                raise ValueError(f'Unexpected candidate cache path: {path}')
            freed += path.stat().st_size
            path.unlink()
            count += 1
    print(f'Pruned {count} unused recoverable candidate files, {freed / 1024**2:.1f} MiB.')


if __name__ == '__main__':
    main()
