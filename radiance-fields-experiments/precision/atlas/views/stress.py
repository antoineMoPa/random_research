"""Evaluate the locked candidate on lighting, framing and alternate source conditions."""

import json
import time
import torch
from torch.nn import functional as F
from compact_geometry import write_html
from ..local import CONFIG
from ..report import publish
from ..scenes import BG
from .check import baseline, compare, renders, angles, thin_mask, native_metrics
from .panel import cases
from .select import signature
from .pipeline import Pipeline
from . import ROOT


def examples(images):
    original = images[:1, ..., :3]
    bg = images.new_tensor(BG)
    yield "64 px source", F.interpolate(
        F.avg_pool2d(original.movedim(-1, 1), 4), scale_factor=4, mode="bilinear", align_corners=False
    ).movedim(1, -1), 0
    yield "White backdrop", torch.where(images[:1, ..., 3:] > 0, original, torch.ones_like(original)), 0
    smaller = F.interpolate((original - bg).movedim(-1, 1), size=206, mode="bilinear", align_corners=False)
    yield "Off-center at 80%", F.pad(smaller, (44, 6, 10, 40)).movedim(1, -1) + bg, 0
    yield "Rear as input", images[3:4, ..., :3], 3
    yield "Low camera", images[4:5, ..., :3], 4
    yield "Side as input", images[2:3, ..., :3], 2


@torch.inference_mode()
def run():
    from ..framing import plain_background

    torch.cuda.set_per_process_memory_fraction(0.41)
    local = baseline()
    selected = json.loads((ROOT / "heldout.json").read_text())
    assert selected["signature"] == signature(json.loads(CONFIG.read_text()), "joint", None)
    pipe = Pipeline("cuda")
    path = ROOT / "stress.json"
    results = {}
    start = time.monotonic()
    for index, (meta, images, cams, truth) in enumerate(cases(True)):
        thin = thin_mask(truth[..., None].expand(-1, -1, -1, -1, 4))
        for group, inp, k in examples(images):
            rgb = plain_background(inp)
            _, (original, atlas, stage), poses, _ = local.reconstruct(inp)
            camera = poses[0]
            raw = local.head(atlas, rgb, poses)
            candidate, _ = pipe.predict(local, atlas, raw, rgb, camera)
            held = [j for j in [4, 5, 0] if j != k][:2]
            requested = angles(camera, [(cams[j][0] - cams[k][0], cams[j][1]) for j in held])
            row = {}
            for name, vol in (
                ("Stage 19", stage),
                ("Atlas-64", atlas),
                ("Atlas-128", original),
                ("Atlas-128 + views", candidate),
            ):
                stats = native_metrics(vol, truth.bool(), thin, camera[0] - cams[k][0])
                stats.update(compare(renders(vol, requested), images[held]))
                row[name] = stats
            results.setdefault(group, []).append(dict(id=meta["id"], fields=row))
        print(index + 1, round(time.monotonic() - start, 1), flush=True)
    write_html(path, json.dumps(results, allow_nan=False))
    publish("Robustness checks complete on the same 48 held-out objects. No weights changed.")


if __name__ == "__main__":
    run()
