"""Measure camera-count generalization of the shared spatial latent attention."""

import argparse
from html import escape
import time

from PIL import Image
import torch

from novel_view import OUT, pipeline, load_parent, write_json, update, append
from novel_view_fusion import CAMERA_GROUPS, generate, evaluation_examples, load_generator
from novel_view_spatial import SpatialFusion
from rolling_orbit import evaluate, summarize, fresh_examples, source_image
from opacity_calibration import held_out_examples
import seen_comparison


class AttentionPipeline:
    def __init__(self, parent, generator, adapter):
        self.parent = parent
        self.generator = generator
        self.adapter = adapter

    def image_field(self, image):
        baseline = self.parent.image_field(image)
        latents = generate(self.generator, image, self.adapter.cameras)
        return self.adapter(baseline, latents)


@torch.inference_mode()
def main(label):
    parent, record = load_parent()
    generator = load_generator()
    path = OUT / "spatial-latent-attention.pt"
    state = torch.load(path, weights_only=True, map_location="cpu")
    digest = pipeline.training.digest(OUT / "generator.pt")
    if state["generator"] != digest:
        raise ValueError("Attention weights must match the evaluated generator")

    from itertools import islice
    example = next(islice(evaluation_examples("held_out", held_out_examples), 2, None))
    _, name, target, rgb = example
    target = target[None].cuda()
    source = source_image(target, rgb, "cuda")
    baseline = parent.image_field(source)
    visual_cameras = ((31, 17), (211, -23), (77, 52))
    def render(field):
        return torch.cat([pipeline.render_field(field, *camera, side=64)[0].flip(0) for camera in visual_cameras], dim=1)
    panels = [render(target), render(baseline)]

    result = dict(label=label, parent=record["checkpoint_sha256"], generator=digest,
                  adapter=pipeline.training.digest(path), configurations={})
    for count, cameras in CAMERA_GROUPS.items():
        adapter = SpatialFusion("latent-attention", cameras).cuda().eval()
        adapter.load_state_dict(state["state"])
        model = AttentionPipeline(parent, generator, adapter)
        panels.append(render(model.image_field(source)))
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(6):
            model.image_field(source)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000 / 6
        config = dict(cameras=cameras, inference_ms=elapsed, latent_bytes=int(count)*2048, cohorts={})
        for cohort, factory in (("seen", seen_comparison.examples), ("held_out", held_out_examples), ("fresh", fresh_examples)):
            rows, _ = evaluate(model, evaluation_examples(cohort, factory), None, f"{count} views {cohort}", "cuda")
            config["cohorts"][cohort] = dict(summary=summarize(rows), rows=rows)
        result["configurations"][count] = config
        print(count, config["cohorts"]["held_out"]["summary"]["clean"], flush=True)
    path = OUT / f"{label}-camera-count.json"
    write_json(path, result)
    image_path = OUT / f"{label}-camera-count.webp"
    Image.fromarray(pipeline.quantize(torch.cat(panels, dim=0)).cpu().numpy()).save(image_path, lossless=True)
    rows = []
    for count, config in result["configurations"].items():
        held = config["cohorts"]["held_out"]["summary"]["clean"]
        fresh = config["cohorts"]["fresh"]["summary"]["clean"]
        rows.append(f'<tr><th>{count}</th><td>{held["iou"]:.2%}</td><td>{held["orbit_iou"]:.2%}</td><td>{fresh["iou"]:.2%}</td><td>{fresh["orbit_iou"]:.2%}</td><td>{config["latent_bytes"]:,}</td><td>{config["inference_ms"]:.1f}</td></tr>')
    report = OUT / f"{label}-camera-count.html"
    report.write_text(f'<!doctype html><meta charset="utf-8"><title>Candidate count comparison</title><style>body{{font:16px system-ui;max-width:900px;margin:auto;background:#f5f7f6}}td,th{{padding:8px;border-bottom:1px solid #ddd}}img{{image-rendering:pixelated;width:100%;max-width:420px}}</style><h1>Spatial attention with different numbers of candidate views</h1><p>Shared generator and fusion weights; camera counts varied only during inference.</p><table><tr><th>Views</th><th>Held voxel</th><th>Held orbit</th><th>Fresh voxel</th><th>Fresh orbit</th><th>FP16 bytes</th><th>GPU milliseconds</th></tr>{"".join(rows)}</table><h2>{escape(name)}</h2><p>Rows are target, original parent, then four, six, ten and fourteen candidate latent views. Columns show three fixed rendering cameras.</p><img src="{image_path.name}"><p><a href="{path.name}">Full clean and noisy scores</a></p>')
    summary = "; ".join(f'{count} views {config["cohorts"]["held_out"]["summary"]["clean"]["iou"]:.2%} held-out voxel IoU' for count, config in result["configurations"].items())
    update("Number of candidate latent views", f'{summary}. The same trained attention weights were used for each camera count. <a href="../../radiance-fields-experiments/data/experiment/novel-view/{report.name}">Visual and numerical comparison</a>.')
    append(dict(event="diagnostic", description=f"{label} variable candidate latent camera counts", checkpoint_sha256=record["checkpoint_sha256"], status=summary, evidence=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    main(args.label)
