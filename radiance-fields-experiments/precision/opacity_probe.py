"""Calibrate soft opacity on known scenes and check unseen views independently."""

import argparse
import json
from statistics import mean

import torch

from precision.evaluate import RUN, loaded, summarize, measure
from precision.benchmark import (
    cases,
    thin_mask,
    geometry,
    TEST,
    encode,
    render_rgba,
    pipeline,
    geometry_models,
    load_cell_model,
    DETAIL,
    write_html,
)
from compact_geometry import evaluation_examples, source_image, seen_examples


def seen():
    for _, name, target, rgb in evaluation_examples("seen", seen_examples):
        target = target[None].cuda()
        source = source_image(target, rgb, "cuda")
        for count in (1, 3):
            cams = (pipeline.ISO,) if count == 1 else (pipeline.ISO, (0, 0), (90, 0))
            images = torch.stack([source, *[pipeline.render_field(target, *c, side=64) for c in cams[1:]]], 1)
            yield name, target, images, cams


def adjusted(base, current, candidate, blend, offset):
    anchor = base[..., 3:].lerp(current[..., 3:], 0.5)
    shape = anchor.lerp(candidate[..., 3:], blend)
    # Only raise uncertain cells, leaving near-empty space transparent.
    changed = (shape + offset * 4 * shape * (1 - shape)).clamp(0, 1)
    return torch.cat((candidate[..., :3], changed), -1)


def choose(data, count):
    selected = [row for row in data if row["count"] == count]
    summary = {}
    for key in selected[0]["scores"]:
        group = [row["scores"][key] for row in selected]
        scores = {m: mean(g[m] for g in group) for m in ("iou", "precision", "recall")}
        scores["flat"] = sum(g["hit"] for g in group) / max(1, sum(g["thin"] for g in group))
        summary[key] = scores
    # Require at least 98% of the anchor precision to discourage thickening.
    valid = [key for key, s in summary.items() if s["precision"] >= 0.98 * summary["0/0"]["precision"]]

    def rank(k):
        s = summary[k]
        return 2 * s["iou"] + 0.15 * s["flat"] + 0.15 * s["precision"]

    best = max(valid, key=rank)
    return dict(key=best, summary=summary)


@torch.inference_mode()
def run(label):
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    model, steps = loaded(RUN / f"{label}.pt")

    def decode(images, cams):
        _, base, code, current = encode(parent, mask, net, images, cams)
        return base, current, model(code, base, current)

    training = []
    for name, target, images, cams in seen():
        base, current, pred = decode(images, cams)
        flat = thin_mask(target)
        scores = {}
        for blend in (0, 0.25, 0.5, 0.75, 1):
            for offset in (0, 0.05, 0.1, 0.15, 0.2, 0.25):
                field = adjusted(base, current, pred, blend, offset)
                scores[f"{blend}/{offset}"] = geometry(field, target, flat)
        training.append(dict(name=name, count=len(cams), scores=scores))
    chosen = {count: choose(training, count) for count in (1, 3)}
    print({k: v["key"] for k, v in chosen.items()}, flush=True)
    rows = []
    for group, name, target, images, cams in cases():
        base, current, pred = decode(images, cams)
        blend, offset = map(float, chosen[len(cams)]["key"].split("/"))
        fields = {
            "calibrated": adjusted(base, current, pred, blend, offset),
            "parent_alpha": torch.cat((pred[..., :3], base[..., 3:]), -1),
            "current_alpha": torch.cat((pred[..., :3], current[..., 3:]), -1),
        }
        refs = [render_rgba(target, c) for c in TEST]
        flat = thin_mask(target)
        scores = {key: measure(f, target, refs, flat)[0] for key, f in fields.items()}
        rows.append(dict(group=group, name=name, count=len(cams), scores=scores))
    summary = summarize(rows)
    write_html(
        RUN / f"calibration-{label}.json",
        json.dumps(dict(steps=steps, chosen=chosen, rows=rows, summary=summary), allow_nan=False),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label")
    run(p.parse_args().label)
