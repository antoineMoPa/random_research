"""End-to-end audit of the live local viewer against the matched 8-bit benchmark."""

import json
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import numpy as np
import torch
from . import WORK
from .benchmark import errors, native_metrics, thin_mask
from .holdout import cases
from .reference import target
from .report import read_run, publish, write_html


def request(images):
    base = "http://127.0.0.1:8765"
    req = Request(
        base + "/model-viewer/reconstruct",
        images.tobytes(),
        headers={"Origin": base, "Content-Type": "application/octet-stream"},
    )
    for attempt in range(4):
        try:
            with urlopen(req, timeout=90) as res:
                return res.read()
        except HTTPError as exc:
            if exc.code != 429 or attempt == 3:
                raise
            time.sleep(2)


def volumes(response):
    offset = 8 + 26624 * 4
    for name, side in [("Learned colors", 128), ("Atlas-64 RGB", 64), ("Stage 19 RGB", 64)]:
        count = side**3 * 4
        rgba = np.frombuffer(response, "<f2", count, offset=offset).reshape(1, side, side, side, 4)
        assert np.isfinite(rgba).all()
        assert rgba.min() >= 0 and rgba.max() <= 1
        assert (rgba[..., :3] <= rgba[..., 3:]).all()
        yield name, torch.as_tensor(rgba.copy(), device="cuda").float()
        offset += count * 2 + 12 * 64 * 64 * 3 * 4
    assert offset == len(response)


@torch.inference_mode()
def check():
    torch.cuda.set_per_process_memory_fraction(0.26)
    reference = read_run("uploadstest")["rows"]
    scores = []
    for i, (row, case) in enumerate(zip(reference, cases("test"), strict=True)):
        name, group, rgb, angles, *_ = case
        assert row["name"] == name
        source = (rgb * 255).round().byte().cpu().numpy()
        output = request(source)
        preferred, distinct = np.frombuffer(output, "<u4", 2)
        assert preferred == 0 and distinct == len(angles)
        if i < 6:
            reordered = source[::-1]
            if len(source) < 12:
                reordered = np.concatenate([reordered, reordered[:1]])
            assert request(reordered) == output, "Ordering or duplicate source changed the returned volume"
        yaw, *_ = errors(row["poses"], row["target"])
        high = target(name, "cuda")
        thin = thin_mask(high[..., None].expand(-1, -1, -1, -1, 4))
        result = {}
        for method, field in volumes(output):
            stats = native_metrics(field, high.bool(), thin, yaw)
            result[method] = stats
            delta = abs(stats["native_iou"] - row["scores"][method]["native_iou"])
            assert delta < 0.001, (i, method, delta)
            print(i, method, round(stats["native_iou"], 5), round(delta, 5), flush=True)
        scores.append(dict(name=name, scores=result))
        time.sleep(0.5)
    write_html(WORK / "viewer-check.json", json.dumps(scores, allow_nan=False))
    publish("Viewer audit finished. Verifying reproducibility and report attachments.")


if __name__ == "__main__":
    check()
