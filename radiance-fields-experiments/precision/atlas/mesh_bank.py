"""Stream licensed meshes to a small, sparse 128³ surface bank with attribution."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from .catalog import source
from . import PROJECT, ROOT, WORK, SEED

sys.path.insert(0, str(PROJECT / "data"))
BANK = WORK / "bank"
INBOX = WORK / "inbox"


def iter_catalog():
    for line in (WORK / "pool.jsonl").open():
        yield json.loads(line)


PINNED = WORK.parents[2] / "atlas-recipe.json"


def training_rows(limit):
    if not PINNED.exists():
        yield from iter_catalog()
        return
    ids = json.loads(PINNED.read_text())["rows"]
    if limit > len(ids):
        raise ValueError("Limit exceeds pinned training pool")
    pool = {r["trellis"]["row"]: r for r in iter_catalog()}
    for i in ids[:limit]:
        yield pool[i]


def fetch_one(item):
    path = INBOX / Path(item["path"]).name
    try:
        source.fetch(dict(item, path=str(path)), 2 * source.MIB)
        return path.stat().st_size
    except (OSError, ValueError) as exc:
        return str(exc)[:100]


def fetch(limit, workers):
    INBOX.mkdir(exist_ok=True)
    count = 0
    errors = 0
    start = time.time()
    batch = []
    with ThreadPoolExecutor(workers) as pool:
        for row in training_rows(limit):
            if count >= limit:
                break
            if (ROOT / row["path"]).exists():
                count += 1
                continue
            if (BANK / (row["source_sha256"] + ".npz")).exists() or (
                INBOX / Path(row["path"]).name
            ).is_file():
                count += 1
                continue
            batch.append(row)
            if len(batch) < workers * 3:
                continue
            if shutil.disk_usage(WORK).free < 7e9:
                raise RuntimeError("Bank space limit reached")
            for status in pool.map(fetch_one, batch):
                if isinstance(status, int):
                    count += 1
                else:
                    errors += 1
                    if errors < 8 or errors % 100 == 0:
                        print("Skipped", errors, status, flush=True)
            batch = []
            if count % (workers * 15) < workers * 3:
                print("fetched", count, errors, round(time.time() - start, 1), flush=True)
            if errors > max(count, 80):
                raise RuntimeError("Excessive source errors")
        if batch:
            for status in pool.map(fetch_one, batch):
                if isinstance(status, int):
                    count += 1
                else:
                    errors += 1
    if errors and PINNED.exists():
        raise RuntimeError("Missing pinned assets. Retry fetch before packing.")
    print("Complete", count, errors, flush=True)


def sparse(obj, seed):
    from radiance_cycle.mesh import surface_colors

    mesh = obj["mesh"]
    rng = np.random.default_rng(seed)
    tri = mesh.triangles.astype("f")
    area = mesh.area_faces
    if not np.isfinite(area).all() or area.sum() <= 0 or len(area) > 100000:
        raise ValueError("Invalid triangle areas or size")
    size = int(np.clip(area.sum() * 56000, 140000, 540000))
    # Stratified sampling by face area. Sorted face indices also localize texture lookup.
    sample = (np.arange(size) + rng.random()) * (area.sum() / size)
    faces = np.searchsorted(np.cumsum(area), sample).clip(max=len(area) - 1)
    uv = rng.random((size, 2), dtype=np.float32)
    flip = uv.sum(1) > 1
    uv[flip] = 1 - uv[flip]
    bary = np.column_stack((1 - uv.sum(1), uv))
    xyz = np.einsum("ijk,ij->ik", tri[faces], bary)
    index = np.rint((xyz + 1) * 63.5).clip(0, 127).astype(np.int32) @ np.array([16384, 128, 1], np.int32)
    # One representative per vertex. Use the actual surface sample for color.
    keys, first = np.unique(index, return_index=True)
    faces = faces[first]
    bary = bary[first]
    colors = surface_colors(obj, faces, bary)
    normal = np.einsum("ijk,ij->ik", mesh.vertex_normals[mesh.faces[faces]], bary)
    light = (
        normal @ np.array([-0.4, 0.8, 0.6]) / np.maximum(np.linalg.norm(normal, axis=1) * np.sqrt(1.16), 1e-8)
    )
    colors[:, :3] *= (0.42 + 0.58 * light.clip(0, 1))[:, None]
    valid = colors[:, 3] > 0.01
    if valid.sum() < 128 or not np.isfinite(colors).all():
        raise ValueError("Insufficient finite foreground")
    values = (colors[valid].clip(0, 1) * 255).round().astype(np.uint8)
    return keys[valid], values


def pack(limit):
    from radiance_cycle.mesh import load_object
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = 16_777_216
    BANK.mkdir(exist_ok=True)
    ready = {p.stem for p in BANK.glob("*.npz")}
    t0 = time.time()
    journal = WORK / "sources.jsonl"
    logged = {json.loads(line)["source_sha256"] for line in journal.open()} if journal.exists() else set()
    bad = WORK / "bad.jsonl"
    rejected = {json.loads(line)["sha"] for line in bad.open()} if bad.exists() else set()
    if PINNED.exists():
        ready.intersection_update(logged)
        rejected.clear()
    while len(ready) < limit:
        previous = len(ready)
        for item in training_rows(limit):
            sha = item["source_sha256"]
            if sha in rejected or sha in ready and sha in logged:
                continue
            if len(ready) >= limit:
                break
            local = ROOT / item["path"]
            temporary = INBOX / local.name
            path = local if local.exists() else temporary
            if not path.is_file():
                if PINNED.exists():
                    raise FileNotFoundError("Run fetch for " + sha)
                continue
            if shutil.disk_usage(WORK).free < 6e9:
                raise RuntimeError("Low disk space")
            try:
                if source.digest(path) != sha:
                    raise ValueError("Digest mismatch")
                obj = load_object(dict(path=path, upright=None))
                keys, values = sparse(obj, SEED + int(sha[:8], 16))
                del obj
            except (
                RuntimeError,
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                AttributeError,
                Image.DecompressionBombError,
                OSError,
                OverflowError,
            ) as exc:
                if PINNED.exists():
                    raise
                with bad.open("a") as f:
                    print(json.dumps(dict(sha=sha, error=str(exc)[:140])), file=f)
                rejected.add(sha)
                continue
            tmp = BANK / (sha + ".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, delta=np.diff(keys, prepend=np.int32(0)), rgba=values)
            tmp.replace(BANK / (sha + ".npz"))
            if sha not in logged:
                with journal.open("a") as f:
                    print(json.dumps(item), file=f)
                logged.add(sha)
            ready.add(sha)
            if path == temporary:
                path.unlink()
            if len(ready) % 100 == 0 or len(ready) < 5:
                print(len(ready), len(rejected), round(time.time() - t0, 2), flush=True)
        if len(ready) == previous:
            pinned = WORK.parents[2] / "atlas-recipe.json"
            if pinned.exists():
                raise RuntimeError("Missing pinned training assets. Retry fetch before packing.")
            time.sleep(15)
    print("Complete", len(ready), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["fetch", "pack"])
    p.add_argument("--limit", type=int, required=True)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    if args.action == "fetch":
        fetch(args.limit, args.workers)
    else:
        pack(args.limit)
