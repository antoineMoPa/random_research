"""Bounded native mesh dataset. Render independently of the sparse voxel supervision."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import time
import numpy as np
from PIL import Image
from . import SEED, WORK
from .audit import RECIPE
from .mesh_bank import iter_catalog, sparse, source
from .scenes import BG, RIG
from radiance_cycle.mesh import load_object, render_mesh

EXTRA = WORK / "native"
COUNT = 12000


def candidates():
    recipe = json.loads(RECIPE.read_text())
    skip = set(
        recipe["rows"] + recipe["demo_rows"] + recipe["independent_rows"] + recipe["gap_rows"]["unseen"]
    )
    if (WORK / "bad.jsonl").exists():
        skip.update(json.loads(line)["sha"] for line in (WORK / "bad.jsonl").open())
    pool = [
        row
        for row in iter_catalog()
        if row["trellis"]["row"] not in skip and row["source_sha256"] not in skip
    ]
    pinned = RECIPE.with_name("atlas-native-recipe.json")
    if pinned.exists():
        by_index = {r["trellis"]["row"]: r for r in pool}
        return [by_index[i] for i in json.loads(pinned.read_text())["rows"]]
    # Sample uniformly through the smaller files. Keep the live download queue short.
    pool = pool[:15500]
    np.random.default_rng(SEED + 29).shuffle(pool)
    return pool


def acquire(item):
    path = EXTRA / Path(item["path"]).name
    try:
        source.fetch(dict(item, path=str(path)), 2 * source.MIB)
        return path
    except (ValueError, OSError) as exc:
        return str(exc)[:100]


def render(obj, seed):
    rng = np.random.default_rng(seed)
    standard = rng.random() < 0.5
    cams = rng.uniform([0, -32], [360, 55], (5, 2))
    if standard:
        cams[:3] = RIG
    views = []
    for a, p in cams:
        img = render_mesh(obj, a, p, 256)
        if not np.isfinite(img).all():
            raise ValueError("Nonfinite RGB or alpha")
        img[..., :3] = img[..., :3] * img[..., 3:] + np.array(BG) * (1 - img[..., 3:])
        views.append((255 * img.clip(0, 1)).round().astype("uint8"))
    return cams.astype("f"), np.stack(views)


def run(limit):
    Image.MAX_IMAGE_PIXELS = 16777216
    EXTRA.mkdir(exist_ok=True)
    journal = EXTRA / "sources.jsonl"
    bad = EXTRA / "bad.jsonl"
    used = {json.loads(line)["source_sha256"] for line in journal.open()} if journal.exists() else set()
    rejected = {json.loads(line)["sha"] for line in bad.open()} if bad.exists() else set()
    start = len(used)
    pinned = RECIPE.with_name("atlas-native-recipe.json")
    if pinned.exists():
        rejected.clear()
        ordered = json.loads(pinned.read_text())["rows"]
        recorded = [json.loads(line)["trellis"]["row"] for line in journal.open()] if journal.exists() else []
        if recorded != ordered[: len(recorded)]:
            raise ValueError("Existing journal has a different training order")
    remaining = [v for v in candidates() if v["source_sha256"] not in used | rejected]
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        queue = []
        for item in remaining:
            if len(used) >= limit:
                break
            if shutil.disk_usage(EXTRA).free < 6.5e9:
                raise RuntimeError("Space limit")
            queue.append((item, pool.submit(acquire, item)))
            if len(queue) < 4 and item is not remaining[-1]:
                continue
            while queue:
                row, job = queue.pop(0)
                data = job.result()
                key = row["source_sha256"]
                path = data if isinstance(data, Path) else None
                try:
                    if not path:
                        raise OSError(data)
                    seed = SEED + int(key[:8], 16)
                    obj = load_object(dict(path=path, upright=None))
                    keys, values = sparse(obj, seed)
                    cams, images = render(obj, seed)
                    del obj
                    tmp = EXTRA / "building.tmp"
                    with tmp.open("wb") as f:
                        np.savez_compressed(
                            f, delta=np.diff(keys, prepend=np.int32(0)), rgba=values, views=images, cams=cams
                        )
                    tmp.replace(EXTRA / (key + ".npz"))
                    with journal.open("a") as f:
                        print(json.dumps(row), file=f)
                    used.add(key)
                except (
                    OSError,
                    ValueError,
                    TypeError,
                    AttributeError,
                    KeyError,
                    IndexError,
                    RuntimeError,
                    OverflowError,
                    Image.DecompressionBombError,
                ) as exc:
                    if pinned.exists():
                        raise RuntimeError(f"Could not prepare pinned mesh {key}. Retry to resume.") from exc
                    with bad.open("a") as f:
                        print(json.dumps(dict(sha=key, error=str(exc)[:125])), file=f)
                    rejected.add(key)
                    if len(rejected) > max(80, len(used) // 5):
                        raise RuntimeError("Too many rejections")
                finally:
                    if path and path.is_file():
                        path.unlink()
                if len(used) % 100 == 0 or len(used) - start <= 5:
                    print(
                        len(used),
                        len(rejected),
                        round((time.monotonic() - t0) / max(1, len(used) - start), 3),
                        round(shutil.disk_usage(EXTRA).free / 1e9, 1),
                        flush=True,
                    )
                if item is not remaining[-1] or len(used) >= limit:
                    break
    if len(used) < limit:
        raise RuntimeError("Insufficient sources")
    if limit == COUNT:
        rows = [json.loads(line)["trellis"]["row"] for line in journal.open()]
        assert len(set(rows)) == COUNT
        if pinned.exists():
            assert rows == ordered
        else:
            pinned.write_text(json.dumps(dict(rows=rows, seed=SEED)) + "\n")
    print("Complete", len(used), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=COUNT)
    run(parser.parse_args().limit)
