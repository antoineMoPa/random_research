"""Second 12,000-object bank. Use exact mesh renders for both input and novel-view supervision."""

import hashlib
import json
import numpy as np
import torch
import torch.nn.functional as F
from . import WORK, SEED, PROJECT
from .scenes import BG, basis, hashes, HOLDOUT
from .expand import EXTRA, COUNT
from .audit import RECIPE


def keys():
    rows = [json.loads(line) for line in (EXTRA / "sources.jsonl").open()]
    ids = [r["source_sha256"] for r in rows]
    assert len(ids) == COUNT and len(set(ids)) == COUNT
    pinned = json.loads(RECIPE.with_name("atlas-native-recipe.json").read_text())
    if [r["trellis"]["row"] for r in rows] != pinned["rows"]:
        raise ValueError("Native training order differs from the reproducible manifest")
    assert not set(ids).intersection(hashes())
    recipe = json.loads(RECIPE.read_text())
    assert not {r["trellis"]["row"] for r in rows}.intersection(
        recipe["independent_rows"] + recipe["demo_rows"] + recipe["gap_rows"]["unseen"]
    )
    return ids


def audit():
    ids = keys()
    primary = hashes()
    training = set(primary[HOLDOUT:] + ids)
    assert len(training) == 24000
    originals = [json.loads(line) for folder in (WORK, EXTRA) for line in (folder / "sources.jsonl").open()]
    assert all(r["attribution"] for r in originals)
    objects = {r["id"] for r in originals}
    legacy = torch.load(PROJECT / "data/99/runs/width164/dataset.pt", map_location="cpu", weights_only=True)[
        "specs"
    ]
    legacy += list(map(json.loads, (PROJECT / "data/105/sources.jsonl").open()))
    exclude = {r.get("source_sha256") for r in legacy} | training | set(primary[:HOLDOUT])
    objects.update(r.get("id") for r in legacy)
    independent = list((WORK / "holdout").glob("*.npz")) + list((WORK / "gap").glob("unseen*.npz"))
    assert len(independent) == 72
    for path in independent:
        with np.load(path) as example:
            meta = json.loads(example["meta"].item())
        assert meta["source_sha256"] not in exclude and meta["id"] not in objects
        exclude.add(meta["source_sha256"])
        objects.add(meta["id"])
    grids = set()
    withheld = set()
    for folder, entries in [(WORK / "bank", primary), (EXTRA, ids)]:
        for key in entries:
            with np.load(folder / (key + ".npz")) as data:
                delta = data["delta"]
                assert delta[0] >= 0 and (delta[1:] > 0).all() and delta.sum() < 128**3
                assert data["rgba"].shape == (len(delta), 4)
                if folder == EXTRA:
                    assert data["views"].shape == (5, 256, 256, 4)
                    assert data["cams"].shape == (5, 2) and np.isfinite(data["cams"]).all()
                group = grids if key in training else withheld
                group.add(hashlib.sha256(delta.tobytes()).digest())
    assert not grids.intersection(withheld)
    print(
        len(training),
        "training files,",
        len(grids),
        "distinct grids,",
        len(withheld),
        "reserved grids and",
        len(independent),
        "additional disjoint evaluation files",
        flush=True,
    )


def read(key):
    with np.load(EXTRA / (key + ".npz")) as data:
        idx = data["delta"].cumsum(dtype=np.int32)
        values = data["rgba"]
        views = data["views"]
        cams = data["cams"]
    return idx, values, views, cams


def dense(idx, values, device):
    volume = torch.zeros((128**3, 4), device=device)
    volume[torch.as_tensor(idx, device=device).long()] = torch.as_tensor(values, device=device).float() / 255
    return volume.reshape(1, 128, 128, 128, 4)


def native_sample(key, index, device="cuda"):
    idx, values, views, cams = read(key)
    rng = np.random.default_rng(SEED + 36000 + index)
    standard = abs(float(cams[0, 0]) - 139) < 0.0001
    n = (
        int(rng.choice([1, 3, 4], p=[0.44, 0.5, 0.06]))
        if standard
        else int(rng.choice([2, 3, 4], p=[0.18, 0.25, 0.57]))
    )
    inputs = cams[:n].copy()
    if not standard or n == 4:
        # Preserve the global frame while simulating relative camera noise.
        dev = rng.choice([1.0, 3.0, 7.0, 12.0])
        inputs += rng.normal(size=inputs.shape) * dev
        inputs[:, 0] %= 360
        inputs[:, 1] = inputs[:, 1].clip(-80, 80)
    image = torch.as_tensor(views, device=device).float() / 255
    image[..., :3] = torch.where(image[..., 3:] <= 0, image.new_tensor(BG), image[..., :3])
    return image[:n, ..., :3], inputs.tolist(), dense(idx, values, device), cams[4].tolist(), image[4]


def ray_patches(target, cam, gen, patches=32, side=10):
    # Sample fine texture and silhouettes using integer pixel centers of the mesh reference.
    fg = target[..., 3]
    x = target.movedim(-1, 0)[None]
    edge = (x - F.avg_pool2d(x, 5, 1, 2)).abs().mean(1)[0]
    prob = (0.02 + fg + edge * 10).flatten()
    center = torch.multinomial(prob, patches, replacement=True, generator=gen)
    axis = torch.arange(side, device=target.device) - side // 2
    v, u = torch.meshgrid(axis, axis, indexing="ij")
    y = (center // 256)[:, None, None].clamp(side // 2, 255 - side // 2) + v
    x = (center % 256)[:, None, None].clamp(side // 2, 255 - side // 2) + u
    coords = (torch.stack([x, y], -1) + 0.5) * (2.16 / 256) - 1.08
    r = basis(target.new_tensor(cam))
    z = (torch.arange(176, device=target.device) + 0.5) * (2.8 / 176) - 1.4
    grid = (coords @ r[:2]).unsqueeze(-2) + z[:, None] * r[2]
    return grid.flip(-1).reshape(1, patches * side, side, 176, 3), target[y, x].movedim(-1, 1)


def patch_error(field, cam, truth, gen):
    from .finetune import render_patches

    grid, reference = ray_patches(truth, cam, gen)
    image, mask = render_patches(field, grid)
    delta = image - reference[:, :3]
    diff = (mask - reference[:, 3:4]).abs()
    residual = delta[:, :, 2:-2, 2:-2] - F.avg_pool2d(delta, 5, 1)
    return delta.abs().mean() + 0.5 * diff.mean() + 2 * residual.abs().mean()


def objective(field, target, cam, image, seed):
    from radiance_cycle.core import render_field
    from .train_hybrid import occupancy

    gen = torch.Generator(device=field.device).manual_seed(SEED + seed)
    a = target[..., 3]
    mass = a.sum().clamp_min(512)
    p = field[..., 3].clamp(1e-7, 1 - 1e-7)
    ce = F.binary_cross_entropy(p, a, reduction="sum") / mass
    occ = occupancy(field, target)
    color = ((field[..., :3] - target[..., :3]).abs().mean(-1) * a).sum() / mass
    patch = patch_error(field, cam, image, gen)
    rendered, alpha = render_field(field, *cam, side=64, steps=144, alpha_aware=True, return_alpha=True)
    ref = F.avg_pool2d(image.movedim(-1, 0)[None], 4).movedim(1, -1)
    area = ref[..., 3].sum().clamp_min(32)
    mae = ((rendered - ref[..., :3]).abs().mean(-1) * ref[..., 3]).sum() / area
    silhouette = (alpha - ref[..., 3]).abs().sum() / area
    values = torch.stack([ce, occ, color, patch, mae, silhouette])
    return values @ values.new_tensor([0.58, 2.8, 3.0, 4.0, 4.0, 1.65]), values


if __name__ == "__main__":
    audit()
