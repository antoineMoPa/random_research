#!/usr/bin/env python3
"""Fetch a small, pinned batch of TRELLIS-500K training meshes for radiance experiments."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
from functools import lru_cache
import gzip
import hashlib
from io import TextIOWrapper
from itertools import islice
import json
from pathlib import Path
import re
import struct
import sys
import time
from tempfile import NamedTemporaryFile
from threading import Lock, Semaphore
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
SUPPORT = ROOT / 'radiance-fields-experiments/data'
CATALOG = SUPPORT / 'radiance_cycle/trellis-assets.json'
CACHE = ROOT / 'data/trellis-500k'
TRELLIS_DATASET = 'JeffreyXiang/TRELLIS-500K'
TRELLIS_CONFIG = 'ObjaverseXL (sketchfab)'
TRELLIS_REVISION = '288b06111bc4d06800293ab087989f852a632af2'
TRELLIS_EVALUATION = f'https://huggingface.co/datasets/{TRELLIS_DATASET}/resolve/{TRELLIS_REVISION}/Toys4k.csv'
OBJAVERSE_REVISION = 'd77892b9b88fbd7967754d6f022fe8fe2bec15a9'
OBJAVERSE = f'https://huggingface.co/datasets/allenai/objaverse/resolve/{OBJAVERSE_REVISION}'
UID_URL = re.compile(r'https://sketchfab\.com/3d-models/([a-f0-9]{32})')
LICENSES = {
    'by': ('CC-BY-4.0', 'https://creativecommons.org/licenses/by/4.0/'),
    'cc0': ('CC0-1.0', 'https://creativecommons.org/publicdomain/zero/1.0/'),
}
MIB = 1024 * 1024
ANNOTATION_LOCKS = defaultdict(Lock)
ANNOTATION_READERS = Semaphore(4)


def open_url(url):
    for attempt in range(4):
        try:
            return urlopen(url, timeout=30)
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            retry_after = error.headers.get('Retry-After', '')
            time.sleep(int(retry_after) if retry_after.isdecimal() else 3 * (attempt + 1))
        except (URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def read_json(url, compressed=False):
    with open_url(url) as response:
        if compressed:
            with gzip.GzipFile(fileobj=response) as unpacked:
                return json.load(unpacked)
        return json.load(response)


@lru_cache(maxsize=24)
def annotations(shard):
    folder = CACHE / 'annotations' / OBJAVERSE_REVISION
    folder.mkdir(parents=True, exist_ok=True)
    cached = folder / f'{shard}.json.gz'
    with ANNOTATION_LOCKS[shard]:
        if cached.exists():
            with gzip.open(cached, 'rt', encoding='utf-8') as file:
                return json.load(file)
        with ANNOTATION_READERS:
            records = download_annotations(shard)
        with NamedTemporaryFile(dir=folder, delete=False) as output:
            temporary = Path(output.name)
            try:
                output.close()
                with gzip.open(temporary, 'wt', compresslevel=1, encoding='utf-8') as file:
                    json.dump(records, file, ensure_ascii=False, separators=(',', ':'))
                temporary.replace(cached)
            finally:
                temporary.unlink(missing_ok=True)
        return records


def download_annotations(shard):
    source = read_json(f'{OBJAVERSE}/metadata/{shard}.json.gz', compressed=True)
    records = {}
    for uid, item in source.items():
        if (item.get('license') not in LICENSES or item.get('isAgeRestricted')
                or item.get('animationCount') or not 0 < (item.get('faceCount') or 0) <= 80_000):
            continue
        author = item.get('user') or {}
        records[uid] = {key: item.get(key) for key in ('license', 'name', 'faceCount')}
        records[uid]['user'] = {key: author.get(key) for key in ('displayName', 'username', 'profileUrl')}
        records[uid]['archives'] = {'glb': {'size': ((item.get('archives') or {}).get('glb') or {}).get('size')}}
    return records


def rows(offset, limit):
    for start in range(offset, offset + limit, 100):
        query = urlencode(dict(dataset=TRELLIS_DATASET, config=TRELLIS_CONFIG,
                               split='train', offset=start, length=min(100, offset + limit - start)))
        page = read_json(f'https://datasets-server.huggingface.co/rows?{query}')
        yield from page['rows']
        if start + len(page['rows']) >= page['num_rows_total']:
            break


def evaluation_hashes():
    with open_url(TRELLIS_EVALUATION) as response:
        return {row['sha256'] for row in csv.DictReader(TextIOWrapper(response, encoding='utf-8'))}


def make_asset(entry, path, annotation, max_bytes, label):
    row = entry['row']
    uid = UID_URL.fullmatch(row['file_identifier'])[1]
    expected = row['sha256']
    license_info = LICENSES.get(annotation.get('license'))
    creator = annotation.get('user') or {}
    title = (annotation.get('name') or '').strip()
    author = creator.get('displayName') or creator.get('username')
    size = (annotation.get('archives', {}).get('glb') or {}).get('size')
    faces = annotation.get('faceCount') or 0
    if not (license_info and title and author and (size is None or size <= max_bytes)):
        return None
    if annotation.get('isAgeRestricted') or annotation.get('animationCount') or not 0 < faces <= 80_000:
        return None
    try:
        captions = json.loads(row['captions'])
    except (TypeError, ValueError):
        return None
    if not isinstance(captions, list):
        return None
    description = next((value.strip() for value in captions if isinstance(value, str) and value.strip()), '')
    if not description:
        return None
    license_id, license_url = license_info
    key = f'trellis-{uid}'
    return dict(
        id=key, name=label or title, path=str((CACHE / f'{uid}.glb').relative_to(ROOT)),
        description=description, description_source='TRELLIS-500K caption',
        source_url=f'{OBJAVERSE}/{path}', source_sha256=expected,
        yaw_degrees=0, license=license_id, license_url=license_url,
        attribution=f'{title} by {author}, {row["file_identifier"]}, {license_id}',
        trellis=dict(dataset=TRELLIS_DATASET, config=TRELLIS_CONFIG, split='train',
                     row=entry['row_idx'], file_identifier=row['file_identifier'],
                     aesthetic_score=row['aesthetic_score']),
        objaverse=dict(revision=OBJAVERSE_REVISION, title=title, author=author,
                       author_url=creator.get('profileUrl')),
    )


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def fetch(asset, max_bytes, validate=None):
    destination = ROOT / asset['path']
    if destination.is_file() and digest(destination) == asset['source_sha256']:
        if validate:
            validate(destination)
        return
    with NamedTemporaryFile(dir=CACHE, suffix='.glb', delete=False) as output:
        temporary = Path(output.name)
        try:
            with open_url(asset['source_url']) as response:
                size = 0
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > max_bytes:
                        raise ValueError(f'mesh exceeds {max_bytes // MIB} MiB or remaining cache capacity')
                    output.write(chunk)
            output.close()
            with temporary.open('rb') as file:
                header = file.read(12)
            if len(header) != 12 or struct.unpack('<4sII', header) != (b'glTF', 2, size):
                raise ValueError('invalid GLB header')
            if digest(temporary) != asset['source_sha256']:
                raise ValueError('SHA-256 differs from the TRELLIS record')
            if validate:
                validate(temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def validate_teacher(path):
    import numpy as np
    from radiance_cycle.mesh import load_object, render_mesh

    try:
        teacher = load_object(dict(path=path, upright=None, yaw_degrees=0))
        image = render_mesh(teacher, 31, 17, 32)
        if not np.isfinite(image).all() or np.count_nonzero(image[..., 3]) < 5:
            raise ValueError('teacher render is empty or invalid')
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f'unsupported radiance mesh: {error}') from error


def save_catalog(assets):
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=CATALOG.parent,
                            delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(dict(version=1, assets=assets), output, indent=2, ensure_ascii=False)
            output.write('\n')
            output.close()
            temporary.replace(CATALOG)
        finally:
            temporary.unlink(missing_ok=True)


def remaining_bytes(max_cache, asset):
    destination = ROOT / asset['path']
    if destination.is_file() and digest(destination) == asset['source_sha256']:
        return destination.stat().st_size
    occupied = sum(path.stat().st_size for path in CACHE.glob('*.glb'))
    return max_cache - occupied


def acquire(args, assets):
    selected = {uid: label for uid, label in args.select or [] if f'trellis-{uid}' not in assets}
    if args.select and not selected:
        print('All selected TRELLIS IDs are already cataloged. Use --restore to verify local mesh files.')
        return
    target_count = args.count or len(selected)

    original = json.loads(CATALOG.with_name('assets.json').read_text())['assets']
    names = {asset['name'].casefold() for asset in [*assets.values(), *original.values()]}
    names.update({'car', 'bench', 'streetlamp'})
    excluded = {asset['source_sha256'] for asset in [*assets.values(), *original.values()]}
    excluded.update(args.exclude)
    excluded.update(evaluation_hashes())
    paths = read_json(f'{OBJAVERSE}/object-paths.json.gz', compressed=True)
    count = 0
    for entry in rows(args.offset, args.max_rows):
        row = entry['row']
        uid_match = UID_URL.fullmatch(row['file_identifier'])
        if not uid_match or row['sha256'] in excluded:
            continue
        uid = uid_match[1]
        if uid in excluded or f'trellis-{uid}' in assets or uid not in paths:
            continue
        if selected and uid not in selected:
            continue
        path = paths[uid]
        metadata = annotations(path.split('/')[1]).get(uid, {})
        asset = make_asset(entry, path, metadata, args.max_asset_mib * MIB, selected.get(uid))
        if not asset or asset['name'].casefold() in names:
            continue
        budget = min(remaining_bytes(args.max_cache_mib * MIB, asset), args.max_asset_mib * MIB)
        if budget <= 0:
            raise SystemExit('TRELLIS mesh cache quota reached')
        try:
            fetch(asset, budget, validate_teacher)
        except (ValueError, HTTPError) as error:
            if isinstance(error, HTTPError) and error.code not in (403, 404, 410):
                raise
            print(f'Skipping {uid}: {error}', file=sys.stderr, flush=True)
            continue
        assets[asset['id']] = asset
        save_catalog(assets)
        names.add(asset['name'].casefold())
        excluded.add(asset['source_sha256'])
        print(f'Added {asset["id"]}: {asset["name"]} ({asset["license"]})', flush=True)
        count += 1
        if count == target_count:
            return
    raise SystemExit(f'Added {count} of {target_count} objects after scanning up to {args.max_rows} rows')


def acquire_parallel(args, assets):
    """Fetch bounded batches and publish the catalog atomically for a concurrent builder."""
    original = json.loads(CATALOG.with_name('assets.json').read_text())['assets']
    known = [*assets.values(), *original.values()]
    names = {asset['name'].casefold() for asset in known} | {'car', 'bench', 'streetlamp'}
    excluded = {asset['source_sha256'] for asset in known} | set(args.exclude) | evaluation_hashes()
    paths = read_json(f'{OBJAVERSE}/object-paths.json.gz', compressed=True)
    max_asset = args.max_asset_mib * MIB
    max_cache = args.max_cache_mib * MIB
    occupied = sum(path.stat().st_size for path in CACHE.glob('*.glb'))
    count = 0

    def eligible():
        for entry in rows(args.offset, args.max_rows):
            row = entry['row']
            match = UID_URL.fullmatch(row.get('file_identifier') or '')
            fingerprint = row.get('sha256')
            if not match or not fingerprint or fingerprint in excluded:
                continue
            uid = match[1]
            if uid in excluded or f'trellis-{uid}' in assets or uid not in paths:
                continue
            excluded.add(fingerprint)
            yield entry, uid, paths[uid]

    def download(task):
        entry, uid, path = task
        try:
            metadata = annotations(path.split('/')[1]).get(uid, {})
            asset = make_asset(entry, path, metadata, budget, None)
            if asset is None:
                return None
            destination = ROOT / asset['path']
            before = destination.stat().st_size if destination.is_file() else 0
            fetch(asset, budget, None if args.defer_teacher_validation else validate_teacher)
            return asset, destination.stat().st_size - before
        except (OSError, ValueError) as error:
            print(f'Skipping {uid}: {error}', file=sys.stderr, flush=True)
            return None

    candidates = eligible()
    with ThreadPoolExecutor(args.workers) as pool:
        while count < args.count:
            batch = list(islice(candidates, min(args.workers, args.count - count)))
            if not batch:
                break
            budget = min(max_asset, (max_cache - occupied) // len(batch))
            if budget < 12:
                raise SystemExit('TRELLIS mesh cache quota reached')
            published = []
            for result in pool.map(download, batch):
                if result is None:
                    continue
                asset, growth = result
                occupied += growth
                if asset['name'].casefold() in names:
                    asset['name'] += ' ' + asset['id'].removeprefix('trellis-')[:8]
                names.add(asset['name'].casefold())
                assets[asset['id']] = asset
                published.append(asset)
            if published:
                save_catalog(assets)
                count += len(published)
                print(f'Added {count} / {args.count} assets, through TRELLIS row '
                      f'{batch[-1][0]["row_idx"]}', flush=True)
    if count < args.count:
        raise SystemExit(f'Added {count} of {args.count} objects after scanning up to {args.max_rows} rows')


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return result


def selected_asset(value):
    uid, _, label = value.partition('=')
    if not re.fullmatch('[a-f0-9]{32}', uid) or not label.strip():
        raise argparse.ArgumentTypeError('expected a Sketchfab UID followed by = and a short training label')
    return uid, label.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument('--count', type=positive_int, help='number of new training meshes to select')
    operation.add_argument('--select', action='append', type=selected_asset, metavar='UID=LABEL',
                           help='select a specific Sketchfab UID and training label; repeat as needed')
    operation.add_argument('--restore', nargs='+', metavar='ID', help='restore selected IDs or pass all')
    parser.add_argument('--offset', type=int, default=0, help='start row in the TRELLIS Sketchfab train split')
    parser.add_argument('--max-rows', type=positive_int, default=300)
    parser.add_argument('--max-asset-mib', type=positive_int, default=8)
    parser.add_argument('--max-cache-mib', type=positive_int, default=512)
    parser.add_argument('--workers', type=positive_int, default=1)
    parser.add_argument('--defer-teacher-validation', action='store_true',
                        help='Validate mesh renders when building dataset rows')
    parser.add_argument('--exclude', action='append', default=[], metavar='UID_OR_SHA256',
                        help='exclude a known held-out Sketchfab UID or mesh SHA-256; repeat as needed')
    args = parser.parse_args()
    if args.offset < 0:
        parser.error('--offset must be nonnegative')
    if (args.workers > 1 or args.defer_teacher_validation) and not args.count:
        parser.error('Parallel acquisition options require --count')

    sys.path.insert(0, str(SUPPORT))
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / 'fetch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assets = json.loads(CATALOG.read_text())['assets'] if CATALOG.exists() else {}
        if args.restore:
            ids = list(assets) if args.restore == ['all'] else args.restore
            unknown = set(ids) - assets.keys()
            if unknown:
                parser.error(f'unknown TRELLIS asset IDs: {", ".join(sorted(unknown))}')
            for key in ids:
                asset = assets[key]
                budget = min(remaining_bytes(args.max_cache_mib * MIB, asset), args.max_asset_mib * MIB)
                fetch(asset, budget)
                print(f'Available {key}: {asset["name"]}', flush=True)
        elif args.workers > 1 or args.defer_teacher_validation:
            acquire_parallel(args, assets)
        else:
            acquire(args, assets)


if __name__ == '__main__':
    main()
