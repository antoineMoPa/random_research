#!/usr/bin/env python3
"""Download a bounded, varied Sand3D selection, or replay its pinned manifest."""
import argparse
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import time
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SELECTION = Path(__file__).with_name('sand3d-assets.json')
SOURCES = ('objaverse', 'cad', 'articraft', 'simready', 'automate', 'nature')
MAX_BYTES = 3_000_000_000


def request(url):
    for attempt in range(4):
        try:
            return urlopen(Request(url, headers={'User-Agent': 'sand3d-research-assets/1.0'}), timeout=120)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def get_json(url):
    with request(url) as response:
        return json.load(response)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def local_path(root, relative):
    path = PurePosixPath(relative)
    if path.is_absolute() or '..' in path.parts or '\\' in relative:
        raise ValueError(f'Unsafe relative path: {relative}')
    target = root / path
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes data directory: {relative}')
    return target


def discover(seed, max_assets, budget, sources=SOURCES, candidate_rows=100):
    rng = random.Random(seed)
    queues = []
    revisions = {}
    for source in sources:
        repo = f'Sandflow/sand3d-{source}'
        revision = get_json(f'https://huggingface.co/api/datasets/{repo}')['sha']
        revisions[repo] = revision
        rows = []
        for offset in range(0, candidate_rows, 100):
            query = urlencode(dict(dataset=repo, config='default', split='train',
                                   offset=offset, length=min(100, candidate_rows-offset)))
            page = get_json(f'https://datasets-server.huggingface.co/rows?{query}')['rows']
            rows.extend(page)
            if len(page) < min(100, candidate_rows-offset):
                break
        families = defaultdict(list)
        for item in rows:
            row = item['row']
            if row.get('license_status') != 'ok' or not row.get('usda_sha256'):
                continue
            if not 0 < row.get('usda_bytes', 0) <= budget:
                continue
            record = {key: row.get(key) for key in (
                'id', 'family', 'subject', 'prompt', 'style', 'source', 'license',
                'source_license', 'attribution', 'license_status', 'sand3d_version',
                'usda_path', 'usda_bytes', 'usda_sha256')}
            record.update(repo=repo, revision=revision,
                          path=f"sources/{source}/{row['id']}.usda")
            families[str(row.get('family'))].append(record)
        groups = list(families.values())
        rng.shuffle(groups)
        for group in groups:
            rng.shuffle(group)
        # Visit each family before taking a second member from any family.
        queue = deque()
        while groups:
            for group in groups:
                queue.append(group.pop())
            groups = [group for group in groups if group]
        queues.append(queue)
        print(f'{repo}: {len(queue)} candidates', flush=True)
    selected = []
    total = 0
    while any(queues) and len(selected) < max_assets:
        for queue in queues:
            if not queue or len(selected) == max_assets:
                continue
            row = queue.popleft()
            if total + row['usda_bytes'] <= budget:
                selected.append(row)
                total += row['usda_bytes']
    if not selected:
        raise ValueError('No eligible assets fit the selection')
    return dict(version=1, seed=seed, candidate_rows_per_source=candidate_rows,
                revisions=revisions, source_bytes=total, assets=selected)


def download(selection, root, budget, write_manifest=True):
    expected = sum(row['usda_bytes'] for row in selection['assets'])
    if expected > budget:
        raise ValueError(f'Selection requires {expected:,} bytes; budget is {budget:,}')
    # Count all files already under sources, including earlier selections.
    source_dir = root / 'sources'
    used = sum(p.stat().st_size for p in source_dir.rglob('*') if p.is_file())
    if used > budget:
        raise ValueError('Existing sources exceed budget')
    for index, row in enumerate(selection['assets'], 1):
        target = local_path(root, row['path'])
        if target.exists():
            if target.stat().st_size == row['usda_bytes'] and file_hash(target) == row['usda_sha256']:
                print(f'[{index}/{len(selection["assets"])}] cached {target.name}', flush=True)
                continue
            raise ValueError(f'Existing file differs from manifest: {target}; remove it to retry')
        if used + row['usda_bytes'] > budget:
            raise ValueError('Existing sources plus selection exceed budget')
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix('.part')
        if partial.exists():
            raise ValueError(f'Remove stale partial download: {partial}')
        url = f"https://huggingface.co/datasets/{row['repo']}/resolve/{row['revision']}/{quote(row['usda_path'], safe='/')}"
        try:
            size = 0
            digest = hashlib.sha256()
            with request(url) as response, partial.open('wb') as stream:
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > row['usda_bytes'] or used + size > budget:
                        raise ValueError('Response exceeds declared size or budget')
                    digest.update(chunk)
                    stream.write(chunk)
            if size != row['usda_bytes'] or digest.hexdigest() != row['usda_sha256']:
                raise ValueError(f'Hash/size mismatch: {target.name}')
            partial.replace(target)
            used += size
            print(f'[{index}/{len(selection["assets"])}] {target.name} ({size:,} bytes)', flush=True)
        finally:
            partial.unlink(missing_ok=True)
    if write_manifest:
        write_json(root / 'manifest.json', selection)
    return used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--manifest', type=Path, default=SELECTION)
    parser.add_argument('--discover', action='store_true', help='Create a new selection instead of replaying the checked-in one')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-assets', type=int, default=120)
    parser.add_argument('--max-bytes', type=int, default=MAX_BYTES)
    parser.add_argument('--candidate-rows', type=int, default=100)
    args = parser.parse_args()
    if not 0 < args.max_bytes <= MAX_BYTES or args.max_assets < 1 or args.candidate_rows < 1:
        parser.error('Use 1..3,000,000,000 bytes and positive asset/candidate counts')
    if args.discover:
        selection = discover(args.seed, args.max_assets, args.max_bytes, candidate_rows=args.candidate_rows)
        write_json(args.manifest, selection)
    else:
        selection = json.loads(args.manifest.read_text())
    used = download(selection, args.data_dir, args.max_bytes)
    print(f'Done: {len(selection["assets"])} assets; {used:,} source bytes')


if __name__ == '__main__':
    main()
