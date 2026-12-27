"""Post-evaluation check for coarse near-duplicates in the 24,000 training files."""

import json
import time
import numpy as np
from compact_geometry import write_html
from .. import WORK
from ..native import EXTRA, keys
from ..scenes import hashes, HOLDOUT
from ..report import publish
from .panel import FOLDER, DEV, TOTAL
from . import ROOT


def coarse(idx):
    cells = np.zeros((16, 16, 16), np.float32)
    cells[idx // 131072, idx // 1024 % 16, idx // 8 % 16] = 1
    return cells


def score(query, bank):
    # Orientation search over quarter-turns about the upright axis.
    matches = query @ bank.T
    totals = query.sum(1, keepdims=True) + bank.sum(1)
    return matches / (totals - matches).clip(min=1)


def audit(extra=False):
    refs = []
    meta = []
    for i in range(TOTAL, TOTAL + 48) if extra else range(DEV, TOTAL):
        with np.load(FOLDER / f"{i:02}.npz") as sample:
            q = coarse(sample["idx"])
            refs.extend(np.rot90(q, k, axes=(0, 2)).flatten() for k in range(4))
            meta.append(json.loads(sample["meta"].item()))
    query = np.stack(refs)
    training = [(WORK / "bank", key) for key in hashes()[HOLDOUT:]] + [(EXTRA, key) for key in keys()]
    assert len(training) == 24000
    assert not {m["source_sha256"] for m in meta}.intersection(k for _, k in training)
    best = np.zeros(len(meta))
    ids = np.zeros(len(meta), int)
    start = time.monotonic()
    for j in range(0, len(training), 250):
        batch = []
        for folder, key in training[j : j + 250]:
            with np.load(folder / (key + ".npz")) as obj:
                batch.append(coarse(obj["delta"].cumsum(dtype=np.int32)).flatten())
        sims = score(query, np.stack(batch)).reshape(len(meta), 4, len(batch)).max(1)
        update = sims.max(1) > best
        best[update] = sims.max(1)[update]
        ids[update] = j + sims.argmax(1)[update]
        if (j + 250) % 1000 == 0:
            print(j + 250, round(time.monotonic() - start, 2), flush=True)
    rows = [
        dict(id=m["id"], nearest=training[k][1], iou=float(s))
        for m, k, s in zip(meta, ids, best, strict=True)
    ]
    print("Median and max", np.median(best), best.max(), flush=True)
    write_html(ROOT / ("replication-neighbors.json" if extra else "neighbors.json"), json.dumps(rows))
    publish("Training-set similarity audit complete on the held-out subjects.")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--replication", action="store_true")
    audit(p.parse_args().replication)
