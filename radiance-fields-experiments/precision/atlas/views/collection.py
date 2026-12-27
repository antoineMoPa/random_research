"""Measure the benefit of real photographs when camera registration is unknown."""

import json
import time
import torch
from compact_geometry import write_html
from ..report import publish
from . import ROOT
from .check import baseline, compare, renders, native_metrics, thin_mask, angles
from .panel import cases


@torch.inference_mode()
def run():
    torch.cuda.set_per_process_memory_fraction(0.39)
    local = baseline()
    groups = {}
    start = time.monotonic()
    for i, (meta, images, cams, truth) in enumerate(cases(True)):
        thin = thin_mask(truth[..., None].expand(-1, -1, -1, -1, 4))
        for n in (2, 3, 4):
            # The index of the chosen yaw origin is observed only for scoring.
            ids = []
            _, volumes, poses, _ = local.reconstruct(images[:n, ..., :3], source_ids=ids)
            anchor = cams[ids[0]][0]
            targets = angles(poses[0], [(y - anchor, p) for y, p in cams[4:]])
            row = {}
            for name, vol in zip(("Atlas-128", "Atlas-64", "Stage 19"), volumes, strict=True):
                stats = native_metrics(vol, truth.bool(), thin, poses[0][0] - anchor)
                stats.update(compare(renders(vol, targets), images[4:]))
                row[name] = stats
            groups.setdefault(str(n), []).append(dict(id=meta["id"], fields=row))
        print(i + 1, round(time.monotonic() - start, 1), flush=True)
    write_html(ROOT / "collection.json", json.dumps(groups, allow_nan=False))
    publish("Matched real-image controls complete. Source cameras inferred from pixels.")


if __name__ == "__main__":
    run()
