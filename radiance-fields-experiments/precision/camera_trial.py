"""Compare camera layouts with matched real or generator-produced input images."""

import argparse
import json

import torch

from precision.benchmark import (
    RUN,
    TEST,
    cases,
    thin_mask,
    encode,
    render_rgba,
    geometry_models,
    load_cell_model,
    DETAIL,
    write_html,
    pipeline,
    embed_rows,
)
from precision.evaluate import measure, loaded, summarize

# Every layout starts with the same benchmark source. Only the other views vary.
LAYOUTS = {
    "one": (),
    "standard": ((0, 0), (90, 0)),
    "orbit": ((259, 35), (19, 35)),
    "opposed": ((259, -30), (19, 32)),
    "overhead": ((319, -20), (49, 75)),
    "six": ((199, -25), (259, 35), (319, -25), (19, 35), (79, -25)),
    "generated3": ((259, -30), (19, 32)),
    "generated6": ((199, -25), (259, 35), (319, -25), (19, 35), (79, -25)),
}


@torch.inference_mode()
def run(checkpoint, ensemble=False):
    from precision.infer import estimate
    from compact_latent import offset_cameras
    from precision.report import publish

    layouts = LAYOUTS
    if ensemble:
        ring = tuple(offset_cameras(pipeline.ISO, 12, "rings"))
        layouts = {"one": ()}
        for n, extra in ((2, LAYOUTS["standard"]), (6, ring[:6]), (12, ring)):
            layouts[f"reference+{n}"] = extra
            layouts[f"generated+{n}"] = extra
        publish(
            "Checking input views · 2, 6 and 12 extra observations versus generated images at the same poses."
        )
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    model, step = loaded(RUN / f"{checkpoint}.pt")
    rows, panels = [], []
    for group, name, target, source, cameras in cases():
        if len(cameras) != 1:
            continue
        refs = [render_rgba(target, c) for c in TEST]
        thin = thin_mask(target)
        scores = {}
        views = [refs]
        common = parent.encode_images(source, cameras)
        for layout, extra in layouts.items():
            cams = cameras + extra
            assert not set(cams).intersection(TEST)
            if layout.startswith("generated"):
                additional = parent.novel_views(common, extra)[..., :3]
            elif extra:
                additional = torch.stack([pipeline.render_field(target, *a, side=64) for a in extra], 1)
            images = torch.cat((source, additional), 1) if extra else source
            if ensemble:
                result = estimate(parent, mask, net, model, images, cams)
            else:
                _, base, code, current = encode(parent, mask, net, images, cams)
                result = model(images, cams, code, base, current)
            scores[layout], pred = measure(result, target, refs, thin)
            views.append(pred)
        if name in ("jet", "cathedral", "Seven-step colored staircase", "Open colored lattice"):
            panels.append(
                dict(
                    name=name,
                    group=group,
                    image=embed_rows([[v[k][0, ..., :3] for k in (0, 1, 4, 6)] for v in views]),
                )
            )
        rows.append(dict(group=group, name=name, count=1, scores=scores))
        if len(rows) % 12 == 0:
            print(len(rows), flush=True)
            if ensemble:
                publish(
                    f"Checking extra camera views · {len(rows)} of 48 objects. Comparing observed and generated inputs."
                )

    summary = summarize(rows)[1]
    prefix = "ensemble-cameras" if ensemble else "cameras"
    write_html(
        RUN / f"{prefix}-{checkpoint}.json",
        json.dumps(
            dict(
                rows=rows,
                summary=summary,
                sha256=pipeline.training.digest(RUN / f"{checkpoint}.pt"),
                steps=step,
                angles=TEST,
                layouts=layouts,
                panels=panels,
            ),
            allow_nan=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--ensemble", action="store_true")
    args = p.parse_args()
    run(args.checkpoint, args.ensemble)
