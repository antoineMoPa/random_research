"""One fixed stress test after model selection, plus paired evaluation summaries."""

import argparse
import json
from statistics import mean

import numpy as np
import torch

from precision.benchmark import (
    RUN,
    TEST,
    encode,
    render_rgba,
    geometry_models,
    load_cell_model,
    DETAIL,
    write_html,
    embed_rows,
    pipeline,
)
from precision.infer import estimate
from precision.flat_cases import cases
from precision.evaluate import measure, loaded, summarize


def paired(rows, reference, trial, keys):
    """Stratified object bootstrap. Intended for independently generated examples."""
    out = {}
    rng = np.random.default_rng(68337)
    for count in (1, 3):
        groups = {}
        for row in rows:
            if row["count"] == count:
                groups.setdefault(row["group"], []).append(row["scores"])
        record = {}
        for metric in keys:
            deltas = []
            bootstrap = []
            for subset in groups.values():
                values = np.array([r[trial][metric] - r[reference][metric] for r in subset])
                deltas.extend(values)
                bootstrap.append(rng.choice(values, size=(5000, len(values)), replace=True))
            samples = np.concatenate(bootstrap, axis=1).mean(1)
            record[metric] = dict(
                mean=mean(deltas),
                interval=np.quantile(samples, [0.025, 0.975]).tolist(),
                positive=int((np.array(deltas) > 0).sum()),
                negative=int((np.array(deltas) < 0).sum()),
            )
        out[count] = record
    return out


@torch.inference_mode()
def confirm(checkpoint):
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    model, step = loaded(RUN / f"{checkpoint}.pt")
    rows = []
    pictures = []
    for group, name, target, images, cams, panel in cases():
        _, base, code, current = encode(parent, mask, net, images, cams)
        candidate = estimate(parent, mask, net, model, images, cams)
        refs = [render_rgba(target, c) for c in TEST]
        assert (panel & (target[..., 3] < 0.5)).sum() == 0 and panel.sum() > 0
        fields = {
            "stage19": base,
            "current": current,
            "one_pass": model(images, cams, code, base, current),
            "selected": candidate,
        }
        views = [refs]
        scores = {}
        for mode, field in fields.items():
            result, pred = measure(field, target, refs, panel)
            result["panel_recall"] = result["hit"] / result["thin"]
            result["panel_near"] = result["near"] / result["thin"]
            scores[mode] = result
            views.append(pred)
        if name.endswith("-0"):
            pictures.append(
                dict(
                    name=name,
                    count=len(cams),
                    rows=["target", *fields],
                    image=embed_rows([[v[k][0, ..., :3] for k in (0, 1, 4, 6)] for v in views]),
                )
            )
        rows.append(dict(group=group, name=name, count=len(cams), scores=scores))
    assert len(rows) == 48
    summary = summarize(rows)
    comparison = {
        key: paired(
            rows,
            key,
            "selected",
            ("iou", "rgb", "detail", "corr", "worst", "silhouette", "panel_recall", "panel_near"),
        )
        for key in ("stage19", "current", "one_pass")
    }
    record = dict(
        checkpoint=checkpoint,
        steps=step,
        sha256=pipeline.training.digest(RUN / f"{checkpoint}.pt"),
        rows=rows,
        summary=summary,
        pairs=comparison,
        panels=pictures,
        angles=TEST,
    )
    write_html(RUN / f"confirm-{checkpoint}.json", json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    confirm(parser.parse_args().checkpoint)
