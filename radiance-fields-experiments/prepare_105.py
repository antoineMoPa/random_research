"""Stream pinned TRELLIS meshes into the classic radiance cache. Resume from the attribution log."""
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from collections import deque
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import os
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / 'data'
OUT = DATA / '105'
ROWS = ROOT / 'data/radiance-field-streamed/rows'
JOURNAL = OUT / 'sources.jsonl'
sys.path[:0] = [str(ROOT / 'scripts'), str(DATA)]
import fetch_radiance_trellis as source
from radiance_cycle.streamed_data import build_row, file_digest, unique_objects
from radiance_cycle.pose_evaluation import UNSEEN

MAX_BYTES = 2 * source.MIB
CONFIG = torch.load(DATA / '95/runs/width164/dataset.pt', mmap=True, weights_only=True)['config']


def download(spec, folder):
    try:
        local = dict(spec, path=str(folder / (spec['id'] + '.glb')))
        source.fetch(local, MAX_BYTES)
        return local
    except (OSError, ValueError) as exc:
        print('Download skipped', spec['id'], exc, flush=True)
        return None


def render(spec):
    if spec is None:
        return False
    try:
        build_row(ROOT, CONFIG, ROWS, spec)
        return True
    except (ValueError, IndexError, AttributeError, KeyError, TypeError, RuntimeError, OSError) as exc:
        print('Render skipped', spec['id'], exc, flush=True)
        return False
    finally:
        Path(spec['path']).unlink(missing_ok=True)


def candidates(existing):
    seen = {s.get('source_sha256') for s in existing} | source.evaluation_hashes()
    seen.update(file_digest(ROOT / 'pages/3d_games_and_rendering_research/neural-lod/jobines' / (n+'.glb')) for n in UNSEEN)
    ids = {s.get('id') for s in existing}
    labels = {s['name'].casefold() for s in existing}
    paths = source.read_json(source.OBJAVERSE + '/object-paths.json.gz', compressed=True)
    print('Loaded Objaverse paths', len(paths), flush=True)
    def page(start):
        return list(source.rows(start, 100))
    with ThreadPoolExecutor(4) as pool:
        for offset in range(37100, 300000, 2000):
            entries = [entry for batch in pool.map(page, range(offset, offset+2000, 100)) for entry in batch]
            entries.sort(key=lambda entry: paths.get(entry['row']['file_identifier'].split('/')[-1], ''))
            for entry in entries:
                row = entry['row']
                match = source.UID_URL.fullmatch(row['file_identifier'])
                if not match or row['sha256'] in seen:
                    continue
                uid = match[1]
                if uid not in paths or 'trellis-'+uid in ids:
                    continue
                path = paths[uid]
                meta = source.annotations(path.split('/')[1]).get(uid, {})
                spec = source.make_asset(entry, path, meta, MAX_BYTES, None)
                if not spec or spec['name'].casefold().replace(' ', '-') in UNSEEN:
                    continue
                if spec['name'].casefold() in labels:
                    spec['name'] += ' ' + uid
                seen.add(spec['source_sha256'])
                ids.add(spec['id'])
                labels.add(spec['name'].casefold())
                yield dict(spec, source_object=spec['id'], upright=None)


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    original = torch.load(DATA / '99/runs/width164/dataset.pt', mmap=True, weights_only=True)['specs']
    saved = [json.loads(line) for line in JOURNAL.read_text().splitlines()] if JOURNAL.exists() else []
    assert len(unique_objects(original + saved)) == 4096 + len(saved)
    print('Resuming with', len(saved), 'new subjects', flush=True)
    with TemporaryDirectory(dir=ROWS) as tmp, ProcessPoolExecutor(3, mp_context=get_context('fork')) as cpu, ThreadPoolExecutor(8) as net:
        # Start CPU workers before opening network connections.
        cpu.submit(render, None).result()
        folder = Path(tmp).resolve()
        def pipeline(items):
            downloads, renders = deque(), deque()
            for spec in items:
                downloads.append((spec, net.submit(download, spec, folder)))
                if len(downloads) >= 20:
                    item, result = downloads.popleft()
                    renders.append((item, cpu.submit(render, result.result())))
                if len(renders) >= 9:
                    yield renders.popleft()
            for item, result in downloads:
                renders.append((item, cpu.submit(render, result.result())))
            yield from renders
        missing = [s for s in saved if not (ROWS / (s['source_sha256']+'.npz')).is_file()]
        for spec, result in pipeline(missing):
            if not result.result():
                raise RuntimeError('Could not restore ' + spec['id'])
        if len(saved) == 4096:
            return
        with JOURNAL.open('a', encoding='utf8') as log:
            for spec, result in pipeline(candidates(original + saved)):
                if not result.result():
                    continue
                print(json.dumps(spec, ensure_ascii=False), file=log, flush=True)
                saved.append(spec)
                if len(saved) % 50 == 0 or len(saved) in (1, 4096):
                    print('Prepared', len(saved), 'of 4096', flush=True)
                if len(saved) == 4096:
                    break
    assert len(saved) == 4096


if __name__ == '__main__':
    main()
