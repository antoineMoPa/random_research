"""Pin source rows and verify that each training item has its own TRELLIS identity."""

import argparse
from collections import Counter
import hashlib
import json
import numpy as np
from . import WORK, SEED
from .scenes import HOLDOUT, NTRAIN
from .catalog import source
from .mesh_bank import BANK, iter_catalog

RECIPE = WORK.parents[2] / "atlas-recipe.json"


def fingerprint(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def commands(color):
    """Run in the radiance-fields-experiments directory with the two baseline bundles installed."""
    final = (
        "--pose matching.pt --ensemble --joint --normalize selective --hybrid native.pt "
        f"--correction sheets.pt --blend --appearance {color}.pt --one one.pt --prior"
    )
    prefix = "python -m precision.atlas."
    actions = [
        "catalog",
        "audit --select",
        "mesh_bank fetch --limit 12064",
        "mesh_bank pack --limit 12064",
        "audit",
        "holdout",
        "gap --prepare",
        "reference",
        "train_pose",
        "train",
        "benchmark --pose pose.pt --register --head atlas128.pt --preserve --name atlas10000 --title 'Full Atlas-128'",
        "finetune",
        "benchmark --pose pose.pt --register --head texture.pt --preserve --name texture6000 --title 'Patch refinement'",
        "gap",
        "matching",
        "depth",
        "train_hybrid",
        "expand",
        "native",
        "train_native native",
        "framing --prepare",
        "framing",
        "train_appearance native.pt",
        "train_appearance native.pt --correct",
        "train_appearance native.pt --sheets",
        "adapt",
        "train_appearance native.pt --one",
    ]
    if color == "contrast":
        actions.append("train_appearance native.pt --contrast")
    actions.extend(
        [
            f"benchmark {final} --name selected{split} --title 'Atlas-128 selected'"
            + (f" --split {split}" if split else "")
            for split in ("", "validation", "unseen", "trained", "test")
        ]
    )
    actions.extend(
        [
            f"benchmark {final} --split test --take {count} --subset {subset} --name testtake{count}{suffix} --title 'Matched views'"
            for subset, suffix in enumerate(["", "b", "c"])
            for count in (1, 2, 3, 4, 6)
        ]
    )
    actions.extend(
        [
            f"benchmark {final} --split test --crops --name testtake0 --title 'Independent framing'",
            f"benchmark {final} --split test --byte-inputs --name uploadstest --title 'Viewer precision'",
            f"local native.pt --pose matching.pt --mode all --joint --sheets --ensemble --one --{color}",
            "unseen",
            "photos",
            "report --select selected --test selectedtest --method 'Learned colors' 'Training and evaluation complete.'",
        ]
    )
    return [prefix + command for command in actions] + ["python -m precision.viewer"]


def audit(color):
    rows = [json.loads(line) for line in (WORK / "sources.jsonl").open() if line.endswith("\n")][
        : HOLDOUT + NTRAIN
    ]
    for field in ("id", "source_sha256", "source_url"):
        if len({row[field] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate {field}")
    keys = []
    for row in rows:
        assert row["attribution"] and row["trellis"]["dataset"] == source.TRELLIS_DATASET
        with np.load(BANK / (row["source_sha256"] + ".npz")) as data:
            delta = data["delta"]
            assert delta.ndim == 1 and (delta[1:] > 0).all() and delta[0] >= 0 and delta.sum() < 128**3
            assert data["rgba"].shape == (len(delta), 4)
            keys.append(hashlib.sha256(delta.tobytes()).digest())
    assert not set(keys[:HOLDOUT]).intersection(keys[HOLDOUT:]), "Holdout collision"
    train = rows[HOLDOUT:]
    stats = dict(
        source_files=len(train),
        unique_grids=len(set(keys[HOLDOUT:])),
        authors=len({r["objaverse"]["author_url"] for r in train}),
        licenses=dict(Counter(r["license"] for r in train)),
        holdout=len(rows[:HOLDOUT]),
    )
    print(stats, flush=True)
    if len(train) != NTRAIN:
        return
    assert stats["unique_grids"] >= 10000
    ids = [r["source_sha256"] for r in rows]
    recipe = dict(
        demo_rows=[75240, 75235, 75293],
        dataset=source.TRELLIS_DATASET,
        revision=source.TRELLIS_REVISION,
        seed=SEED,
        summary=stats,
        ordered_hash_digest=fingerprint(ids),
        holdout_first=HOLDOUT,
        training_originals=NTRAIN,
        training_pairs=8000,
        pose=dict(epochs=4, batch=12),
        reconstruction=dict(steps=10000, batch=2, tile=24),
        commands=commands(color),
        live_check="python -m precision.atlas.viewer_check",
        extra_training_originals=12000,
        extra_recipe="atlas-native-recipe.json",
        prerequisites="Run from radiance-fields-experiments with the original Stage 19 and Atlas-64 checkpoints, project data, legacy training manifests and CUDA environment available. Weights and datasets are local.",
        alternative_runs=[
            "train_direct",
            "train_native point --limit 2500",
            "train_native robust",
            "train_appearance native.pt --contrast",
        ],
        rows=[r["trellis"]["row"] for r in rows],
    )
    assert len(set(recipe["rows"])) == len(rows)
    if RECIPE.exists():
        prior = json.loads(RECIPE.read_text())
        if prior["ordered_hash_digest"] != recipe["ordered_hash_digest"]:
            raise ValueError("Unexpected training sample order")
        if "independent_rows" in prior:
            recipe["independent_rows"] = prior["independent_rows"]
        if "gap_rows" in prior:
            recipe["gap_rows"] = prior["gap_rows"]
    RECIPE.write_text(json.dumps(recipe, ensure_ascii=False) + "\n")


def select():
    recipe = json.loads(RECIPE.read_text())
    assert recipe["revision"] == source.TRELLIS_REVISION
    by_row = {r["trellis"]["row"]: r for r in iter_catalog()}
    rows = [by_row[i] for i in recipe["rows"]]
    assert fingerprint([r["source_sha256"] for r in rows]) == recipe["ordered_hash_digest"]
    rows.extend(by_row[i] for i in recipe.get("independent_rows", []))
    rows.extend(by_row[i] for i in recipe.get("demo_rows", []))
    rows.extend(by_row[i] for i in recipe.get("gap_rows", {}).get("unseen", []))
    extra = RECIPE.with_name("atlas-native-recipe.json")
    if extra.exists():
        rows.extend(by_row[i] for i in json.loads(extra.read_text())["rows"])
    views = RECIPE.with_name("atlas-views-recipe.json")
    if views.exists():
        used = {r["trellis"]["row"] for r in rows}
        panel = json.loads(views.read_text())
        rows.extend(by_row[i] for i in panel["rows"] + panel.get("replication", []) if i not in used)
    assert len({r["source_sha256"] for r in rows}) == len(rows)
    path = WORK / "pool.jsonl"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for r in rows:
            print(json.dumps(r), file=f)
    tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--select", action="store_true")
    p.add_argument("--color", choices=["appearance", "contrast"])
    args = p.parse_args()
    if args.select:
        select()
    else:
        color = args.color
        if not color and RECIPE.exists():
            color = (
                "contrast"
                if any("--contrast" in action for action in json.loads(RECIPE.read_text())["commands"])
                else "appearance"
            )
        audit(color or "appearance")
