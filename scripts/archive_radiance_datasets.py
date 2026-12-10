"""Reversibly compress completed, checkpoint-free growth datasets when disk is tight."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'radiance-fields-experiments/data'
sys.path.insert(0, str(DATA))
from radiance_cycle.dataset_storage import archive_dataset, restore_dataset


def paths(number):
    out = DATA / str(number)
    record = json.loads((out / 'provenance.json').read_text())
    return out, record, out / 'runs' / f"width{record['config']['width']}" / 'dataset.pt'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--older-than', type=int, metavar='EXPERIMENT')
    group.add_argument('--restore', type=int, metavar='EXPERIMENT')
    args = parser.parse_args()
    if args.restore is not None:
        _, record, dataset = paths(args.restore)
        print(restore_dataset(dataset, record['dataset_sha256']))
        return
    for number in range(84, args.older_than):
        out = DATA / str(number)
        if not (out / 'provenance.json').is_file() or not (out / 'index.html').is_file():
            continue
        out, record, dataset = paths(number)
        if not dataset.is_file() or (out / record['checkpoint']).is_file() or (dataset.parent / 'time-limit.pt').is_file():
            continue
        before = dataset.stat().st_size
        archived = archive_dataset(dataset, record['dataset_sha256'], ROOT)
        print(f'Archived experiment {number}: {before:,} → {archived.stat().st_size:,} bytes', flush=True)


if __name__ == '__main__':
    main()
