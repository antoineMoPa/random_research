"""Compare newly trained originals and independent meshes using identical RGB renders."""

import argparse
import json
from pathlib import Path
import random
import numpy as np
import torch
from . import WORK, PROJECT, SEED
from .audit import RECIPE
from .mesh_bank import INBOX, iter_catalog, source
from .scenes import BG, RIG, HOLDOUT
from .benchmark import controls, Model, score, thin_mask, NOVEL, load_pose, errors
from .refine import load_head
from .surface import preserve
from .report import publish, write_html
from radiance_cycle.mesh import load_object, render_mesh
from radiance_cycle.data import surface_field

FOLDER = WORK / "gap"
SIZE = 24


def prepare():
    FOLDER.mkdir(exist_ok=True)
    data = PROJECT / "data"
    old = torch.load(data / "99/runs/width164/dataset.pt", map_location="cpu", weights_only=True)["specs"]
    old += list(map(json.loads, (data / "105/sources.jsonl").open()))
    exclude = {v.get("source_sha256") for v in old}
    prior_ids = {v.get("id") for v in old}
    recipe = json.loads(RECIPE.read_text())
    train = set(recipe["rows"][HOLDOUT:])
    other = set(recipe["rows"][:HOLDOUT] + recipe["independent_rows"] + recipe["demo_rows"])
    pool = {"trained": [], "unseen": []}
    for item in iter_catalog():
        i = item["trellis"]["row"]
        if i in other or item["source_sha256"] in exclude or item["id"] in prior_ids:
            continue
        if not 0 < item["bytes"] <= 500000:
            continue
        pool["trained" if i in train else "unseen"].append(item)
    for group, items in pool.items():
        print(group, len(items), flush=True)
        random.Random(SEED + 81).shuffle(items)
        if "gap_rows" in recipe:
            by_id = {item["trellis"]["row"]: item for item in items}
            items = [by_id[i] for i in recipe["gap_rows"][group]]
        count = 0
        for item in items:
            name = Path(item["path"]).name
            path = INBOX / name
            idx = count
            try:
                if not path.exists():
                    source.fetch(dict(item, path=str(path)), 2 * source.MIB)
                assert source.digest(path) == item["source_sha256"]
                obj = load_object(dict(path=path, upright=None))
                views = np.stack([render_mesh(obj, *cam, 256) for cam in RIG + NOVEL])
                if not np.isfinite(views).all() or views[..., 3].sum((1, 2)).min() < 140:
                    continue
                views[..., :3] = views[..., :3] * views[..., 3:] + np.array(BG) * (1 - views[..., 3:])
                low = surface_field(obj, 64, 300000, SEED + idx).numpy().reshape(-1, 4)
                active = np.flatnonzero(low[:, 3] > 0.01)
                if len(active) < 64:
                    continue
                np.savez_compressed(
                    FOLDER / f"{group}{idx:02}.npz",
                    i=active,
                    v=low[active],
                    rgb=views.astype("e"),
                    meta=json.dumps(item),
                )
                count += 1
                print(group, count, item["trellis"]["row"], flush=True)
                if count >= SIZE:
                    break
            except (
                OSError,
                ValueError,
                RuntimeError,
                TypeError,
                IndexError,
                AttributeError,
                KeyError,
            ) as exc:
                print(type(exc).__name__, flush=True)
        assert count == SIZE
    pin()


def pin():
    recipe = json.loads(RECIPE.read_text())
    groups = {}
    for group in ("trained", "unseen"):
        ids = []
        for i in range(SIZE):
            with np.load(FOLDER / f"{group}{i:02}.npz") as data:
                ids.append(json.loads(data["meta"].item())["trellis"]["row"])
        groups[group] = ids
    assert set(groups["trained"]).issubset(recipe["rows"][HOLDOUT:])
    assert not set(groups["unseen"]).intersection(
        recipe["rows"] + recipe["independent_rows"] + recipe["demo_rows"]
    )
    recipe["gap_rows"] = groups
    RECIPE.write_text(json.dumps(recipe) + "\n")


@torch.inference_mode()
def evaluate():
    from .register import register

    torch.cuda.set_per_process_memory_fraction(0.47)
    model = Model("cuda")
    net = load_pose()
    heads = {}
    for label, key, expected in (
        ("2,500 updates", "step2500", 2500),
        ("5,000 updates", "step5000", 5000),
        ("10,000 updates", "atlas128", 10000),
        ("Refined 128", "texture", 6000),
    ):
        head, step = load_head(WORK / (key + ".pt"), "cuda")
        assert step == expected
        heads[label] = head
    records = []
    for group in ("trained", "unseen"):
        for i in range(SIZE):
            with np.load(FOLDER / f"{group}{i:02}.npz") as data:
                views = torch.tensor(data["rgb"], device="cuda", dtype=torch.float32)
                low = torch.zeros((64**3, 4), device="cuda")
                low[torch.tensor(data["i"], device="cuda")] = torch.tensor(data["v"], device="cuda")
                low = low.reshape(1, 64, 64, 64, 4)
                item = json.loads(data["meta"].item())
            flat = thin_mask(low)
            for count in (1, 3):
                inputs = views[:count, ..., :3]
                ids, cams = register(net, inputs)
                selected = inputs[ids]
                delta, yaw, pitch = errors(cams, [RIG[k] for k in ids])
                stage, base = controls(model, selected, cams)
                methods = {"Stage 19": stage, "Atlas-64": base}
                for name, head in heads.items():
                    raw = head(base, selected, cams)
                    methods[name] = preserve(base, raw, count == 1)
                stats = {
                    k: score(v, views[3:], low[..., 3] >= 0.5, flat, delta, False)[0]
                    for k, v in methods.items()
                }
                records.append(
                    dict(
                        group=group,
                        count=count,
                        scores=stats,
                        yaw=yaw,
                        pitch=pitch,
                        source=item["trellis"]["row"],
                    )
                )
            print(group, i + 1, flush=True)
    write_html(WORK / "generalization.json", json.dumps(records, allow_nan=False))
    summarize(records)


def summarize(records):
    rng = np.random.default_rng(SEED)
    html = """<section><h2>Do training objects look better?</h2><p>24 training originals and 24 unseen sources, each rendered directly from meshes with the same camera setup.
    Both groups exclude the legacy training lists. Each reconstruction gets one or three images and is scored from two new angles.
    The intervals below resample objects within each group 5,000 times. They reflect sampling uncertainty and do not control for differences in object difficulty.</p>"""
    for count in (1, 3):
        html += (
            f"<h3>{count} input"
            + ("s" if count > 1 else "")
            + '</h3><div class="scroll"><table><tr><th>Model</th><th>RGB trained ↓</th><th>RGB unseen ↓</th><th>Unseen minus trained · 95% interval</th><th>Silhouette trained ↑</th><th>Silhouette unseen ↑</th></tr>'
        )
        idx = rng.integers(0, SIZE, (2, 5000, SIZE))
        for method in records[0]["scores"]:
            values = np.array(
                [
                    [
                        [r["scores"][method][metric] for metric in ("rgb", "silhouette", "detail", "surface")]
                        for r in records
                        if r["group"] == group and r["count"] == count
                    ]
                    for group in ("trained", "unseen")
                ]
            )
            means = values.mean(1)
            boot = values[1, idx[1]].mean(1) - values[0, idx[0]].mean(1)
            interval = np.quantile(boot, [0.025, 0.975], axis=0)
            print(count, method, means.round(4).tolist(), interval.round(4).tolist(), flush=True)
            html += f"<tr><td>{method}</td><td>{means[0,0]:.3f}</td><td>{means[1,0]:.3f}</td><td>{interval[0,0]:+.3f} to {interval[1,0]:+.3f}</td><td>{means[0,1]:.1%}</td><td>{means[1,1]:.1%}</td></tr>"
        html += "</table></div>"
    html += "<p>All Atlas-128 variants use coarse anchors. A similar error on both groups can indicate limited reconstruction quality even on familiar meshes. This small diagnostic cannot rule out memorization or failures on real photographs.</p></section>"
    write_html(WORK / "gap.html", html)
    publish(
        "Full reconstruction and texture passes complete. See the training versus unseen comparison in latest.html."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true")
    if p.parse_args().prepare:
        prepare()
    else:
        evaluate()


def comparison_cases(group):
    """Use the same 24 shapes for one- and three-photo experiments."""
    for i in range(SIZE):
        with np.load(FOLDER / f"{group}{i:02}.npz") as data:
            meta = json.loads(data["meta"].item())
            low = torch.zeros((64**3, 4), device="cuda")
            low[torch.as_tensor(data["i"], device="cuda")] = torch.as_tensor(data["v"], device="cuda")
            views = torch.as_tensor(data["rgb"], device="cuda", dtype=torch.float32)
        for n in (1, 3):
            yield (
                meta["id"],
                group.capitalize() + (" single" if n == 1 else " trio"),
                views[:n, ..., :3].flip(0),
                list(RIG[:n])[::-1],
                low.reshape(1, 64, 64, 64, 4),
                views[3:],
            )
