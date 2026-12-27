"""Add a second test panel after locking the model. Never replace the first panel."""

import json
from pathlib import Path
from PIL import Image
import numpy as np
from .panel import PLAN, FOLDER, TOTAL, candidates, INBOX, source, render


def prepare():
    Image.MAX_IMAGE_PIXELS = 16777216
    plan = json.loads(PLAN.read_text())
    hashes = set()
    ids = set()
    for i in range(TOTAL):
        with np.load(FOLDER / f"{i:02}.npz") as data:
            meta = json.loads(data["meta"].item())
            hashes.add(meta["source_sha256"])
            ids.add(meta["id"])
    accepted = []
    for row in candidates(extra=True):
        if len(accepted) == 48:
            break
        if row["source_sha256"] in hashes or row["id"] in ids:
            continue
        i = TOTAL + len(accepted)
        file = FOLDER / f"{i:02}.npz"
        if file.exists():
            with np.load(file) as data:
                if json.loads(data["meta"].item())["id"] != row["id"]:
                    continue
        else:
            path = INBOX / Path(row["path"]).name
            try:
                if not path.exists():
                    source.fetch(dict(row, path=str(path)), 2 * source.MIB)
                sample = render(row, path, i)
            except (
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                OSError,
                RuntimeError,
                AttributeError,
            ) as exc:
                if "replication" in plan:
                    raise
                print("Skipped", str(exc)[:120], flush=True)
                continue
            tmp = file.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **sample)
            tmp.replace(file)
        hashes.add(row["source_sha256"])
        ids.add(row["id"])
        accepted.append(row["trellis"]["row"])
        print(len(accepted), i, flush=True)
    assert len(accepted) == 48
    if "replication" in plan:
        assert accepted == plan["replication"]
    else:
        plan["replication"] = accepted
        PLAN.write_text(json.dumps(plan) + "\n")


if __name__ == "__main__":
    prepare()
