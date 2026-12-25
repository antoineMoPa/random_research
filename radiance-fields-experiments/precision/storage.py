"""Measure storage and error for FP16 vs INT8 local codes with fixed poses."""

import argparse
from io import BytesIO
import json
from statistics import mean
import time

import numpy as np
import torch

from precision.benchmark import (
    RUN,
    TEST,
    cases,
    thin_mask,
    render_rgba,
    geometry_models,
    load_cell_model,
    DETAIL,
    write_html,
)
from precision.infer import estimate, fingerprint
from precision.evaluate import measure, loaded, summarize
from precision.report import publish


@torch.inference_mode()
def run():
    weights = fingerprint(DETAIL / "cells-image.pt", RUN / "projected.pt")
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    model, _ = loaded(RUN / "projected.pt")
    rows = []
    for group, name, target, images, cams in cases():
        refs = [render_rgba(target, c) for c in TEST]
        thin = thin_mask(target)
        scores = {}
        for bits in (16, 8):
            slot = {}
            torch.cuda.synchronize()
            start = time.perf_counter()
            field = estimate(parent, mask, net, model, images, cams, slot, bits)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            metadata = dict(version=1, weights=weights, bits=bits, cameras=cams)
            archive = BytesIO()
            np.savez_compressed(archive, metadata=json.dumps(metadata), **slot)
            score, _ = measure(field, target, refs, thin)
            score.update(bytes=archive.tell(), seconds=elapsed)
            scores[str(bits)] = score
        rows.append(dict(group=group, name=name, count=len(cams), scores=scores))
        if len(rows) % 24 == 0:
            publish(
                f"Checking archive precision · {len(rows)} of 96 image input sets. Selected model frozen."
            )
            print(len(rows), flush=True)
    summary = summarize(rows)
    deltas = {m: [x["scores"]["8"][m] - x["scores"]["16"][m] for x in rows] for m in ("iou", "detail", "rgb")}
    changes = {m: dict(mean=mean(v), max_abs=max(map(abs, v))) for m, v in deltas.items()}
    print(changes)
    write_html(
        RUN / "ensemble-storage.json",
        json.dumps(
            dict(
                weights=weights,
                rows=rows,
                summary=summary,
                changes=changes,
                device=torch.cuda.get_device_name(),
            ),
            allow_nan=False,
        ),
    )


@torch.inference_mode()
def repack():
    """Ablate a second pass through the voxel codec after eight-view fusion."""
    from compact_cell_detail import (
        sparse_cell_payload,
        restore_cell_payload,
        quantize_local_values,
        decode_local_values,
    )
    from precision.harmonics import encode
    from compact_local_detail import pipeline

    weights = fingerprint(DETAIL / "cells-image.pt", RUN / "projected.pt")
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    model, _ = loaded(RUN / "projected.pt")
    rows = []
    publish("Measuring what is lost when eight aligned predictions are compressed into one voxel latent.")
    for group, name, target, images, cams in cases():
        field = estimate(parent, mask, net, model, images, cams)
        refs = [render_rgba(target, c) for c in TEST]
        thin = thin_mask(target)
        scores = {"full": measure(field, target, refs, thin)[0]}
        source = pipeline.render_field(field, *pipeline.ISO, side=64, alpha_aware=True)
        latent, base, code, _ = encode(parent, mask, net, source[:, None], (pipeline.ISO,), field)
        idx, values = sparse_cell_payload(code)
        for bits in (16, 8):
            payload = dict(indices=idx, values=values)
            if bits == 8:
                compressed, scale = quantize_local_values(values)
                keep = np.any(compressed != 0, axis=1)
                payload.update(indices=idx[keep], values=compressed[keep], scale=scale)
                restored = decode_local_values(compressed[keep], scale)
            else:
                restored = values
            decoded = net.decode_cells(
                base, latent, restore_cell_payload(payload["indices"], restored, "cuda")
            )
            score, _ = measure(decoded, target, refs, thin)
            metadata = dict(
                parent_sha256=weights["parent"],
                cell_sha256=weights["cells"],
                cell_side=63,
                channels=8,
                cell_bits=bits,
                source_camera=pipeline.ISO,
                source_cameras=[pipeline.ISO],
                input_route="voxel",
                repacked=True,
            )
            archive = BytesIO()
            np.savez_compressed(
                archive,
                metadata=json.dumps(metadata),
                global_latent=latent[0].half().cpu().numpy(),
                **payload,
            )
            score.update(bytes=archive.tell())
            if name == "jet" and len(cams) == 3:
                (RUN / f"jet-repacked-{bits}.npz").write_bytes(archive.getvalue())
            scores[str(bits)] = score
        rows.append(dict(group=group, name=name, count=len(cams), scores=scores))
        if len(rows) % 24 == 0:
            publish(f"Checking single-latent compression · {len(rows)} of 96 image input sets.")
            print(len(rows), flush=True)
    summary = summarize(rows)
    write_html(
        RUN / "repacked.json", json.dumps(dict(weights=weights, rows=rows, summary=summary), allow_nan=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repack", action="store_true")
    if parser.parse_args().repack:
        repack()
    else:
        run()
