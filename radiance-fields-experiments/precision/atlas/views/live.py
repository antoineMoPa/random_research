"""Check the local HTTP path, including the actual FP16 field and byte previews."""

import json
import time
import urllib.request
import numpy as np
import torch
from compact_geometry import write_html
from ..report import publish
from ..scenes import RIG
from ..benchmark import align
from .panel import cases
from . import ROOT


def response(rgb, port):
    base = f"http://127.0.0.1:{port}"
    data = (rgb * 255).round().byte().contiguous().numpy().tobytes()
    request = urllib.request.Request(
        base + "/model-viewer/reconstruct",
        data=data,
        headers={"Content-Type": "application/octet-stream", "Origin": base, "X-Atlas-Views": "3"},
    )
    with urllib.request.urlopen(request, timeout=90) as stream:
        body = stream.read()
    offset = 8 + 4 * 26624
    size = offset + 8 * (128**3 + 2 * 64**3) + 3 * 12 * 64**2 * 3 * 4
    assert len(body) == size + 3 * 256**2 * 3
    assert tuple(np.frombuffer(body, "<u4", 2)) == (0, 1)
    field = np.frombuffer(body, "<f2", 128**3 * 4, offset).reshape(1, 128, 128, 128, 4)
    views = np.frombuffer(body, np.uint8, offset=size).reshape(256, 3, 256, 3).transpose(1, 0, 2, 3)
    assert np.isfinite(field).all() and all(v.std() > 1 for v in views)
    return torch.from_numpy(field[..., 3].astype("f")), views


def run(port=8765, replication=False):
    held = json.loads((ROOT / ("repeat.json" if replication else "heldout.json")).read_text())
    results = []
    for i, (meta, images, cams, truth) in enumerate(cases(True, "cpu", extra=replication)):
        t = time.monotonic()
        alpha, views = response(images[:1, ..., :3], port)
        seconds = time.monotonic() - t
        found = align(1 - (1 - alpha) ** (127 / 63), RIG[0][0] - cams[0][0]) >= 0.5
        iou = float((found & truth.bool()).sum() / (found | truth.bool()).sum().clamp_min(1))
        reference = held["rows"][i]
        assert meta["id"] == reference["id"]
        delta = abs(iou - reference["fields"]["Atlas-128 + views"]["native_iou"])
        print(i + 1, round(seconds, 3), round(delta, 6), flush=True)
        results.append(dict(id=meta["id"], seconds=seconds, delta=delta))
    if max(r["delta"] for r in results) > 0.002:
        raise ValueError("Viewer has drifted from the evaluated geometry")
    write_html(ROOT / ("repeat-live.json" if replication else "live.json"), json.dumps(results))
    publish(
        "Local viewer check complete for the second 48 objects."
        if replication
        else "Local viewer verified against the first 48 single-image test results."
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--replication", action="store_true")
    run(replication=parser.parse_args().replication)
