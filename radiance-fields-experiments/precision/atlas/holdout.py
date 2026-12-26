"""Withheld GLBs rendered independently of the training point renderer."""

import json
import time

import numpy as np
import torch
from precision.scale_data import NOVEL
from radiance_cycle.mesh import load_object, render_mesh
from radiance_cycle.data import surface_field
from . import SEED, WORK
from .mesh_bank import INBOX, iter_catalog, source
from .scenes import BG, hashes
from .audit import RECIPE

FOLDER = WORK / "holdout"
COUNTS = (2, 3, 4, 6, 8, 12)


def prepare():
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = 16_777_216
    FOLDER.mkdir(exist_ok=True)
    excluded = set(hashes())
    blocked = (
        {json.loads(line)["sha"] for line in (WORK / "bad.jsonl").open()}
        if (WORK / "bad.jsonl").exists()
        else set()
    )
    recipe = json.loads(RECIPE.read_text())
    ids = recipe.get("independent_rows")
    pool = list(iter_catalog())
    if ids:
        by_idx = {r["trellis"]["row"]: r for r in pool}
        pool = [by_idx[idx] for idx in ids]
    accepted = []
    t0 = time.monotonic()
    for item in pool:
        idx = len(accepted)
        if idx >= 48:
            break
        digest = item["source_sha256"]
        if digest in excluded or digest in blocked:
            continue
        path = INBOX / (item["id"].removeprefix("trellis-") + ".glb")
        target = FOLDER / f"{idx:02}.npz"
        if target.is_file():
            with np.load(target) as data:
                meta = json.loads(data["meta"].item())
            if meta["source_sha256"] != digest:
                continue
            accepted.append(meta)
            continue
        if ids and not path.exists():
            source.fetch(dict(item, path=str(path)), 2 * source.MIB)
        if not path.exists() or source.digest(path) != digest:
            continue
        try:
            obj = load_object(dict(name=item["id"], path=path, upright=None))
            low = surface_field(obj, 64, 300000, SEED + idx).numpy().reshape(-1, 4)
            occupied = np.flatnonzero(low[:, 3] > 0.01)
            if len(occupied) < 64:
                continue
            rng = np.random.default_rng(SEED + 400 + idx)
            angles = rng.uniform([0, -30], [360, 55], (COUNTS[idx % len(COUNTS)], 2)).tolist()
            views = np.stack([render_mesh(obj, *cam, 256) for cam in angles + list(NOVEL)])
            if not np.isfinite(views).all() or np.min(views[..., 3].sum((1, 2))) < 140:
                continue
            views[..., :3] = views[..., :3] * views[..., 3:] + np.array(BG) * (1 - views[..., 3:])
        except (
            RuntimeError,
            ValueError,
            AttributeError,
            TypeError,
            OSError,
            KeyError,
            IndexError,
            Image.DecompressionBombError,
        ) as exc:
            print("skip", type(exc).__name__, flush=True)
            continue
        tmp = target.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, views=views.astype("e"), angles=angles, i=occupied, v=low[occupied], meta=json.dumps(item)
        )
        tmp.replace(target)
        accepted.append(item)
        print(len(accepted), len(angles), round(time.monotonic() - t0, 1), flush=True)
    assert len(accepted) == 48
    recipe["independent_rows"] = [r["trellis"]["row"] for r in accepted]
    assert not set(recipe["independent_rows"]).intersection(recipe["rows"])
    RECIPE.write_text(json.dumps(recipe) + "\n")


def cases(split):
    indices = range(12) if split == "validation" else range(12, 48)
    for i in indices:
        with np.load(FOLDER / f"{i:02}.npz") as data:
            meta = json.loads(data["meta"].item())
            angles = data["angles"].tolist()
            low = torch.zeros((64**3, 4), device="cuda")
            low[torch.as_tensor(data["i"], device="cuda")] = torch.as_tensor(data["v"], device="cuda")
            views = torch.as_tensor(data["views"], device="cuda", dtype=torch.float32)
        yield (
            meta["id"],
            f"{len(angles)} irregular images",
            views[:-2, ..., :3],
            angles,
            low.reshape(1, 64, 64, 64, 4),
            views[-2:],
        )


if __name__ == "__main__":
    prepare()
