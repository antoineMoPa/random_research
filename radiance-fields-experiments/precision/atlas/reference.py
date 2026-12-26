"""Generate dense native mesh supervision for evaluation only."""

from pathlib import Path
import json
import numpy as np
import torch
from . import WORK, SEED
from .mesh_bank import INBOX, source
from radiance_cycle.mesh import load_object
from radiance_cycle.data import surface_field

REF = WORK / "references"


def prepare():
    REF.mkdir(exist_ok=True)
    paths = sorted((WORK / "gap").glob("unseen*.npz")) + sorted((WORK / "holdout").glob("*.npz"))
    assert len(paths) == 72
    paths += sorted((WORK / "gap").glob("trained*.npz"))
    assert len(paths) == 96
    for i, path in enumerate(paths):
        with np.load(path) as sample:
            meta = json.loads(sample["meta"].item())
        output = REF / (meta["id"] + ".npy")
        if output.exists():
            continue
        glb = INBOX / Path(meta["path"]).name
        assert source.digest(glb) == meta["source_sha256"]
        obj = load_object(dict(path=glb, upright=None))
        high = surface_field(obj, 128, 1200000, SEED + 201 + i, opacity_only=True)
        occupied = np.flatnonzero(high.numpy().reshape(-1) >= 0.5).astype(np.int32)
        np.save(output, occupied)
        print(i + 1, len(occupied), flush=True)


def target(name, device):
    idx = np.load(REF / (name + ".npy"))
    volume = torch.zeros(128**3, device=device)
    volume[torch.as_tensor(idx, device=device).long()] = 1.0
    return volume.reshape(1, 128, 128, 128)


if __name__ == "__main__":
    prepare()
