"""One source, three requested views, two additional angles and a mesh-space reference."""

import json
from pathlib import Path
import numpy as np
import torch
from .. import PROJECT, WORK
from . import SEED, ROOT
from ..audit import RECIPE
from ..mesh_bank import INBOX, source, iter_catalog
from ..scenes import BG
from radiance_cycle.mesh import load_object, render_mesh
from radiance_cycle.data import surface_field

VIEWS = ((65.0, 10.0), (-65.0, 10.0), (180.0, 25.0))
HELD = ((119.0, -10.0), (-119.0, 37.0))
PLAN = RECIPE.with_name("atlas-views-recipe.json")
FOLDER = ROOT / "panel"
DEV = 24
TOTAL = 72


def candidates(extra=False):
    recipe = json.loads(RECIPE.read_text())
    legacy = torch.load(PROJECT / "data/99/runs/width164/dataset.pt", weights_only=True, map_location="cpu")[
        "specs"
    ]
    legacy += list(map(json.loads, (PROJECT / "data/105/sources.jsonl").open()))
    training = [
        json.loads(s) for f in [WORK / "sources.jsonl", WORK / "native/sources.jsonl"] for s in f.open()
    ]
    ids = {r.get("id") for r in training + legacy}
    hashed = {r.get("source_sha256") for r in training + legacy}
    available = {
        r["trellis"]["row"]: r
        for r in iter_catalog()
        if r["id"] not in ids and r["source_sha256"] not in hashed
    }
    plan = json.loads(PLAN.read_text()) if PLAN.exists() else {}
    if plan and (not extra or "replication" in plan):
        yield from (available[i] for i in plan["replication" if extra else "rows"])
        return
    develop = recipe["independent_rows"][:12] + recipe["gap_rows"]["unseen"][:12]
    if not extra:
        yield from (available[i] for i in develop)
    skip = set(recipe["gap_rows"]["unseen"] + recipe["demo_rows"] + recipe["independent_rows"])
    if extra:
        skip.update(plan["rows"])
    fresh = [v for k, v in available.items() if k not in skip and 0 < v["bytes"] < 1200000]
    np.random.default_rng(SEED + 785 + int(extra)).shuffle(fresh)
    yield from fresh


def render(item, path, i):
    assert source.digest(path) == item["source_sha256"]
    obj = load_object(dict(path=path, upright=None))
    rng = np.random.default_rng(SEED + 7000 + i)
    yaw = float(rng.uniform(0, 360))
    pitch = 35.26438968 if i % 3 == 0 else float(rng.uniform(-25, 55))
    cams = [(yaw, pitch)] + [((yaw + d) % 360, p) for d, p in VIEWS + HELD]
    views = np.stack([render_mesh(obj, *cam, 256) for cam in cams])
    if not np.isfinite(views).all() or views[..., 3].sum((1, 2)).min() < 100:
        raise ValueError("Missing surface")
    views[..., :3] = views[..., :3] * views[..., 3:] + np.array(BG) * (1 - views[..., 3:])
    field = surface_field(obj, 128, 1200000, SEED + 2999 + i, opacity_only=True)
    idx = np.flatnonzero(field.numpy().reshape(-1) >= 0.5).astype(np.int32)
    if len(idx) < 200:
        raise ValueError("Insufficient surface")
    return dict(
        views=np.rint(255 * views.clip(0, 1)).astype("uint8"), idx=idx, cams=cams, meta=json.dumps(item)
    )


def prepare():
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = 16777216
    FOLDER.mkdir(exist_ok=True)
    accepted = []
    for row in candidates():
        i = len(accepted)
        if i == TOTAL:
            break
        file = FOLDER / f"{i:02}.npz"
        if file.exists():
            with np.load(file) as data:
                existing = json.loads(data["meta"].item())
            if existing["source_sha256"] != row["source_sha256"]:
                if PLAN.exists():
                    raise ValueError(f"Different evaluation sample already present at {file}")
                continue
        else:
            path = INBOX / Path(row["path"]).name
            try:
                if not path.exists():
                    source.fetch(dict(row, path=str(path)), 2 * source.MIB)
                sample = render(row, path, i)
                tmp = file.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **sample)
                tmp.replace(file)
            except (
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                OSError,
                RuntimeError,
                AttributeError,
            ) as exc:
                print("Skipped", str(exc)[:100], flush=True)
                if PLAN.exists() or i < DEV or not path.exists():
                    raise
                continue
        accepted.append(row)
        print(len(accepted), row["trellis"]["row"], flush=True)
    assert len({v["id"] for v in accepted}) == TOTAL
    assert len({v["source_sha256"] for v in accepted}) == TOTAL
    if not PLAN.exists():
        PLAN.write_text(
            json.dumps(
                dict(
                    rows=[r["trellis"]["row"] for r in accepted],
                    development=DEV,
                    seed=SEED,
                    requested=VIEWS,
                    held=HELD,
                    revision=source.TRELLIS_REVISION,
                )
            )
            + "\n"
        )


def cases(test=False, device="cuda", extra=False):
    for i in range(TOTAL, TOTAL + 48) if extra else range(DEV, TOTAL) if test else range(DEV):
        with np.load(FOLDER / f"{i:02}.npz") as data:
            images = torch.as_tensor(data["views"], device=device).float() / 255
            images[..., :3] = torch.where(images[..., 3:] > 0, images[..., :3], images.new_tensor(BG))
            field = torch.zeros(128**3, device=device)
            field[torch.as_tensor(data["idx"], device=device).long()] = 1
            yield json.loads(data["meta"].item()), images, data["cams"].tolist(), field.reshape(
                1, 128, 128, 128
            )


if __name__ == "__main__":
    prepare()


def angles(camera, offsets=VIEWS):
    return [((camera[0] + delta) % 360, pitch) for delta, pitch in offsets]
