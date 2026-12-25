"""Canonicalize rotated and reflected predictions, then fuse without target access."""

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
from precision.evaluate import measure, summarize, loaded


def transform_cameras(cams, turns, mirror):
    return [(((-a if mirror else a) + turns * 90) % 360, b) for a, b in cams]


def transform(images, cams, turns, mirror):
    poses = transform_cameras(cams, turns, mirror)
    return (images.flip(3) if mirror else images), poses


def world(field, turns, mirror):
    return torch.rot90(field.flip(1) if mirror else field, -turns, (1, 3))


def restore(field, turns, mirror):
    aligned = torch.rot90(field, turns, (1, 3))
    return aligned.flip(1) if mirror else aligned


def check(device):
    torch.manual_seed(16)
    field = torch.rand((1, 16, 16, 16, 4), device=device)
    field[..., 3] *= 0.2
    cams = ((141, 26), (18, -32))
    render = lambda f, c: torch.stack([pipeline.render_field(f, *a, side=24, steps=32) for a in c], 1)
    images = render(field, cams)
    for turn in range(4):
        for mirror in (False, True):
            rotated = world(field, turn, mirror)
            assert torch.equal(restore(rotated, turn, mirror), field)
            rgb, pose = transform(images, cams, turn, mirror)
            torch.testing.assert_close(rgb, render(rotated, pose), rtol=0, atol=2e-5)


def combine(fields):
    stack = torch.stack(fields)
    mass = stack[..., 3:]
    rgb = (stack[..., :3] * mass).sum(0) / mass.sum(0).clamp_min(1e-6)
    return torch.cat((rgb, mass.mean(0)), -1)


def predict(parent, mask, net, images, cams, model=None):
    fields = []
    for mirror in (False, True):
        for turn in range(4):
            rgb, poses = transform(images, cams, turn, mirror)
            _, base, code, field = encode(parent, mask, net, rgb, poses)
            if model is not None:
                field = model(rgb, poses, code, base, field)
            fields.append(restore(field, turn, mirror))
    return fields


@torch.inference_mode()
def run(checkpoint=None):
    check("cuda")
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    model = loaded(RUN / f"{checkpoint}.pt")[0] if checkpoint else None
    rows, panels = [], []
    for group, name, target, images, cams in cases():
        fields = predict(parent, mask, net, images, cams, model)
        full = combine(fields)
        modes = {
            "mirror": combine([fields[0], fields[4]]),
            "rotations": combine(fields[:4]),
            "all": full,
            "anchored": fields[0].lerp(full, 0.5),
        }
        if model is not None:
            # Restore consensus opacity without elevating isolated low-density floaters.
            a = full[..., 3:]
            consensus = (a + 0.1 * 4 * a * (1 - a)).clamp(0, 1)
            modes["consensus"] = torch.cat((full[..., :3], consensus), -1)
            modes["anchored_shape"] = torch.cat((full[..., :3], fields[0][..., 3:].lerp(consensus, 0.3)), -1)
        refs = [render_rgba(target, c) for c in TEST]
        thin = thin_mask(target)
        scores = {}
        views = [refs, [render_rgba(fields[0], c) for c in TEST]]
        for mode, field in modes.items():
            scores[mode], pred = measure(field, target, refs, thin)
            views.append(pred)
        if name in ("jet", "cathedral", "Seven-step colored staircase"):
            panels.append(
                dict(
                    name=name,
                    count=len(cams),
                    group=group,
                    image=embed_rows([[v[k][0, ..., :3] for k in (0, 1, 4, 6)] for v in views]),
                )
            )
        rows.append(dict(group=group, name=name, count=len(cams), scores=scores))
        if len(rows) % 24 == 0:
            print(len(rows), flush=True)
    summary = summarize(rows)
    suffix = f"-{checkpoint}" if checkpoint else ""
    write_html(
        RUN / f"pose-ensemble{suffix}.json",
        json.dumps(dict(rows=rows, summary=summary, panels=panels), allow_nan=False),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    run(parser.parse_args().checkpoint)
