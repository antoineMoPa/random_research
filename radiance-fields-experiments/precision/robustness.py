"""Fixed-model sensitivity to input pose mistakes and ordinary raster noise."""

import json
import torch
from precision.benchmark import (
    RUN,
    TEST,
    cases,
    geometry_models,
    DETAIL,
    load_cell_model,
    render_rgba,
    thin_mask,
    write_html,
    pipeline,
)
from precision.evaluate import measure, loaded, summarize
from precision.infer import estimate
from precision.report import publish


@torch.inference_mode()
def run():
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    decoder, _ = loaded(RUN / "projected.pt")
    generator = torch.Generator(device="cuda").manual_seed(20261231)
    rows = []
    publish("Checking the frozen model with small camera-angle errors and pixel noise.")
    for group, name, target, images, cameras in cases():
        refs = [render_rgba(target, c) for c in TEST]
        flat = thin_mask(target)
        noisy = (images + torch.randn(images.shape, device="cuda", generator=generator) * (5 / 255)).clamp(
            0, 1
        )
        shifted = tuple(
            (yaw + (-1) ** i * 5, pitch + (3 if i != 2 else -3)) for i, (yaw, pitch) in enumerate(cameras)
        )
        scores = {}
        for mode, source, poses in (("pose", images, shifted), ("noise", noisy, cameras)):
            code = parent.encode_images(source, poses).half().float()
            base = parent.reconstruct(code, True, poses[0])
            field = estimate(parent, mask, net, decoder, source, poses)
            scores[f"stage19-{mode}"] = measure(base, target, refs, flat)[0]
            scores[mode] = measure(field, target, refs, flat)[0]
        rows.append(dict(group=group, name=name, count=len(cameras), scores=scores))
        if len(rows) % 24 == 0:
            print(len(rows), flush=True)
            publish(f"Verifying camera and pixel noise sensitivity · {len(rows)} of 96 input sets.")
    summary = summarize(rows)
    record = dict(rows=rows, summary=summary, sha256=pipeline.training.digest(RUN / "projected.pt"))
    write_html(RUN / "robustness.json", json.dumps(record, allow_nan=False))
    publish()


if __name__ == "__main__":
    run()
