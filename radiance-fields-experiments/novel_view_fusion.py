"""Fit and evaluate candidate-image and compact per-camera latent fusion adapters."""

import argparse
import base64
from html import escape
import json
from io import BytesIO
from statistics import mean
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image

from novel_view import (
    OUT,
    CACHE,
    VIEWS,
    FUSION_VIEWS,
    SEED,
    ViewGenerator,
    arrays,
    pose,
    load_parent,
    write_json,
    update,
    pipeline,
    append,
)
from rolling_orbit import CAMERAS, orbit_scores, source_image, variants, fresh_examples
from opacity_calibration import held_out_examples
from latent_noise_probe import geometry
import seen_comparison

CAMERA_SET = tuple(VIEWS[i] for i in FUSION_VIEWS)
DIAGONAL_CAMERAS = tuple((yaw, pitch) for yaw in (45, 135, 225, 315) for pitch in (35, -35))
CAMERA_GROUPS = {
    4: CAMERA_SET[:4],
    6: CAMERA_SET,
    10: CAMERA_SET + tuple(DIAGONAL_CAMERAS[index] for index in (0, 3, 4, 7)),
    14: CAMERA_SET + DIAGONAL_CAMERAS,
}
MODES = ("control", "rgb", "mean", "concat", "attention")
EVAL_MODES = MODES + tuple(f"{mode}-direct" for mode in MODES)


def load_generator():
    saved = torch.load(OUT / "generator.pt", weights_only=True, map_location="cpu")
    model = (
        ViewGenerator(
            saved.get("pose_film", False),
            saved.get("geometric", False),
            saved.get("composite", False),
            saved.get("source_pose", False),
            saved.get("pixel_lift", False),
        )
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    model.load_state_dict(saved["state"])
    return model


def generate(model, image, cameras, *, rgb=False, source_camera=None):
    batch = len(image)
    coordinates = pose(cameras, image.device)
    source_coordinates = (
        None
        if source_camera is None
        else pose([source_camera], image.device).expand(batch, -1)
    )
    features = model.encode_source(image, source_coordinates)
    world = None
    if model.geometric:
        world = model.world_features(features, image, source_coordinates)
        world = world[:, None].expand(-1, len(cameras), -1, -1, -1, -1).flatten(0, 1)
    features = features[:, None].expand(-1, len(cameras), -1)
    coordinates = coordinates[None].expand(batch, -1, -1)
    latent = model.condition_features(features.flatten(0, 1), coordinates.flatten(0, 1), world)
    return (model.render(latent) if rgb else latent).unflatten(0, (batch, len(cameras)))


class Fusion(nn.Module):
    def __init__(self, mode, dim=32768):
        super().__init__()
        self.mode = mode
        self.base = nn.Sequential(nn.Linear(dim, 256), nn.LayerNorm(256), nn.SiLU())
        if mode == "rgb":
            self.image = nn.Sequential(
                nn.Conv2d(4, 16, 4, 2, 1),
                nn.SiLU(),
                nn.Conv2d(16, 32, 4, 2, 1),
                nn.SiLU(),
                nn.Conv2d(32, 16, 4, 2, 1),
                nn.SiLU(),
                nn.Flatten(),
            )
        if mode != "control":
            self.view = nn.Sequential(
                nn.Linear(1024 + 8, 256), nn.LayerNorm(256), nn.SiLU()
            )
        if mode == "attention":
            self.attention = nn.MultiheadAttention(256, 4, batch_first=True)
        width = (
            256
            if mode == "control"
            else (256 * (1 + len(CAMERA_SET)) if mode in ("rgb", "concat") else 512)
        )
        self.output = nn.Sequential(
            nn.Linear(width, 256), nn.SiLU(), nn.Linear(256, dim)
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, base, candidates=None):
        features = self.base(base)
        if self.mode == "control":
            return base + self.output(features).float()
        batch = len(base)
        if self.mode == "rgb":
            candidates = self.image(candidates.flatten(0, 1).movedim(-1, 1)).unflatten(
                0, (batch, len(CAMERA_SET))
            )
        else:
            candidates = candidates.flatten(2)
        coords = pose(CAMERA_SET, base.device)[None].expand(batch, -1, -1)
        views = self.view(torch.cat((candidates, coords), -1))
        if self.mode == "mean":
            combined = views.mean(1)
        elif self.mode == "attention":
            combined = self.attention(
                features[:, None], views, views, need_weights=False
            )[0][:, 0]
        else:
            combined = views.flatten(1)
        return base + self.output(torch.cat((features, combined), -1)).float()


@torch.no_grad()
def cache_generated():
    source, _, _, ready = arrays(include_codes=False)
    ids = np.flatnonzero(ready)
    model = load_generator()
    # Compare real storage of uint8 decoded images with the FP16 intermediate.
    latent_path = CACHE / "generated-latent.npy"
    latents = np.lib.format.open_memmap(
        latent_path,
        mode="w+",
        dtype="float16",
        shape=(len(ready), len(CAMERA_SET), 16, 8, 8),
    )
    images = np.lib.format.open_memmap(
        CACHE / "generated-rgb.npy",
        mode="w+",
        dtype="uint8",
        shape=(len(ready), len(CAMERA_SET), 64, 64, 4),
    )
    for start in range(0, len(ids), 32):
        batch = ids[start : start + 32]
        inputs = torch.from_numpy(source[batch]).cuda().float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            latent = generate(model, inputs, CAMERA_SET)
            decoded = model.render(latent.flatten(0, 1)).unflatten(
                0, (len(batch), len(CAMERA_SET))
            )
        latents[batch] = latent.half().cpu().numpy()
        images[batch] = pipeline.quantize(decoded).cpu().numpy()
        if start % 2048 == 0:
            print("Generated", start, "/", len(ids), flush=True)
    latents.flush()
    images.flush()
    meta = dict(
        generator=pipeline.training.digest(OUT / "generator.pt"),
        rows=len(ids),
        latent_bytes_per_view=2048,
        rgba_bytes_per_view=16384,
        cameras=CAMERA_SET,
        latent_cache_bytes=latent_path.stat().st_size,
        rgba_cache_bytes=(CACHE / "generated-rgb.npy").stat().st_size,
    )
    sample = []
    for index in ids[:32]:
        for rgba in images[index]:
            buffer = BytesIO()
            Image.fromarray(rgba).save(buffer, format="WEBP", lossless=True, exact=True)
            sample.append(buffer.tell())
    meta["sample_mean_lossless_webp_bytes"] = mean(sample)
    write_json(CACHE / "generated-latent.json", meta)
    write_json(OUT / "candidate-storage.json", meta)


def fit(mode, steps, rate=0.0005):
    source, _, codes, ready = arrays()
    ids = np.flatnonzero(ready)
    meta = json.loads((CACHE / "generated-latent.json").read_text())
    parent_digest = json.loads((CACHE / "metadata.json").read_text())["parent"]
    assert meta["generator"] == pipeline.training.digest(OUT / "generator.pt") and meta[
        "rows"
    ] == len(ids)
    latents = np.load(
        CACHE / ("generated-rgb.npy" if mode == "rgb" else "generated-latent.npy"),
        mmap_mode="r",
    )
    model = Fusion(mode).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=rate * 0.1
    )
    rng = np.random.default_rng(SEED)
    # Read the same deterministic minibatches in each ablation. Codes are FP16
    # cache values from the frozen image and voxel encoders, not ground-truth views.
    history = []
    gpu_cache = (
        codes.nbytes + latents.nbytes < torch.cuda.mem_get_info()[0] - 1500 * 1024**2
    )
    if gpu_cache:
        codes = torch.from_numpy(codes).cuda()
        latents = torch.from_numpy(latents).cuda()
        print("Using GPU FP16 code cache", flush=True)
    started = time.time()
    for step in range(1, steps + 1):
        batch = rng.choice(ids, 64)
        if gpu_cache:
            base, target = codes[batch].float().unbind(1)
            candidates = None if mode == "control" else latents[batch].float()
        else:
            base, target = torch.from_numpy(codes[batch]).cuda().float().unbind(1)
            candidates = (
                None
                if mode == "control"
                else torch.from_numpy(latents[batch]).cuda().float()
            )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if mode == "rgb":
                candidates = candidates / 255
            prediction = model(base, candidates)
            loss = F.mse_loss(prediction, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 200 == 0 or step == steps:
            history.append(
                dict(
                    step=step,
                    loss=float(loss),
                    control=float(F.mse_loss(base, target)),
                    seconds=time.time() - started,
                )
            )
            print(mode, history[-1], flush=True)
        if step % 1000 == 0 or step == steps:
            path = OUT / f"fusion-{mode}.pt"
            pending = path.with_suffix(".pending")
            torch.save(
                dict(
                    state=model.state_dict(),
                    mode=mode,
                    steps=step,
                    generator=meta["generator"],
                    parent=parent_digest,
                    history=history,
                ),
                pending,
            )
            pending.replace(path)


def view_score(prediction, target):
    a, b = prediction[..., 3] >= 0.5, target[..., 3] >= 0.5
    union = a | b
    per_view = (a & b).flatten(1).sum(1) / union.flatten(1).sum(1).clamp_min(1)
    return dict(
        silhouette_iou=float(per_view.mean()),
        rgb_mae=float((prediction[..., :3] - target[..., :3]).abs().mean()),
        foreground_mae=float(
            ((prediction[..., :3] - target[..., :3]).abs().mean(-1) * union).sum()
            / union.sum().clamp_min(1)
        ),
    )


def average(rows):
    return {
        route: {key: mean(row[route][key] for row in rows) for key in rows[0][route]}
        for route in rows[0]
    }


def evaluation_examples(cohort, factory):
    """Cache exactly the canonical evaluator's CPU fields and original source images."""
    path = CACHE / f"evaluation-{cohort}.pt"
    if path.is_file():
        yield from torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        return
    rows = []
    for example in factory():
        rows.append(example)
        yield example
    pending = path.with_suffix(".pending")
    torch.save(rows, pending)
    pending.replace(path)


@torch.inference_mode()
def evaluate(label, modes=(), spatial=()):
    generator = load_generator()
    parent, record = load_parent()
    adapters = {}
    for mode in modes:
        adapter = Fusion(mode.removesuffix("-direct")).cuda().eval()
        saved = torch.load(
            OUT / f"fusion-{mode}.pt", weights_only=True, map_location="cpu"
        )
        assert saved["generator"] == pipeline.training.digest(OUT / "generator.pt")
        adapter.load_state_dict(saved["state"])
        adapters[mode] = adapter
    spatial_adapters = {}
    if spatial:
        from novel_view_spatial import SpatialFusion

        for mode in spatial:
            saved = torch.load(
                OUT / f"spatial-{mode}.pt", weights_only=True, map_location="cpu"
            )
            adapter = SpatialFusion(mode, saved.get("cameras", CAMERA_SET)).cuda().eval()
            assert saved["generator"] == pipeline.training.digest(OUT / "generator.pt")
            adapter.load_state_dict(saved["state"])
            spatial_adapters[mode] = adapter
    result = dict(
        label=label,
        parent=record["checkpoint_sha256"],
        generator=pipeline.training.digest(OUT / "generator.pt"),
        generator_bytes=(OUT / "generator.pt").stat().st_size,
        fusion_cameras={"spatial-" + mode: adapter.cameras for mode, adapter in spatial_adapters.items()},
        quality_accepted=False,
        cohorts={},
    )
    gallery = []
    # Canonical orbit and the three off-grid novel camera coordinates are measured independently.
    novel = tuple(pipeline.NOVEL)
    for cohort, factory in (
        ("seen", seen_comparison.examples),
        ("held_out", held_out_examples),
        ("fresh", fresh_examples),
    ):
        examples = evaluation_examples(cohort, factory)
        rows = []
        for index, (group, name, target, rgb) in enumerate(examples):
            target = target[None].cuda()
            source = source_image(target, rgb, "cuda")
            if cohort == "seen" and index == 0:

                def timed(action):
                    action()
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for _ in range(10):
                        action()
                    torch.cuda.synchronize()
                    return (time.perf_counter() - start) * 100

                result["timing_ms"] = dict(
                    six_latents=timed(lambda: generate(generator, source, CAMERA_SET)),
                    six_images=timed(
                        lambda: generate(generator, source, CAMERA_SET, rgb=True)
                    ),
                    baseline_voxel=timed(lambda: parent.image_field(source)),
                )
            base = parent.image_code(source).float()
            field = parent.decode_image(base, source)
            pred_views = generate(generator, source, novel, rgb=True)[0]
            latents = (
                generate(generator, source, CAMERA_SET).float()
                if modes or spatial
                else None
            )
            full = (
                generator.render(latents.flatten(0, 1)).unflatten(
                    0, (1, len(CAMERA_SET))
                )
                if any(mode.startswith("rgb") for mode in (*modes, *spatial))
                else None
            )
            if full is not None:
                full = pipeline.quantize(full).float() / 255
            outputs = {"baseline": field}
            for mode, adapter in adapters.items():
                outputs[mode] = parent.decode_image(
                    adapter(base, full if adapter.mode == "rgb" else latents), source
                )
            for mode, adapter in spatial_adapters.items():
                values = full if mode.startswith("rgb") else latents
                if adapter.cameras != CAMERA_SET:
                    values = generate(generator, source, adapter.cameras, rgb=mode.startswith("rgb"))
                    if mode.startswith("rgb"):
                        values = pipeline.quantize(values).float() / 255
                outputs["spatial-" + mode] = adapter(
                    field, values
                )
            references = [
                pipeline.render_field(
                    target, *cam, side=40, steps=48, return_alpha=True
                )
                for cam in CAMERAS
            ]
            scores = {}
            for route, value in outputs.items():
                metrics = orbit_scores(value, target, references)
                metrics.pop("view_iou")
                metrics.pop("symmetry_error")
                alpha = target[..., 3]
                metrics["voxel_rgb_mae"] = float(
                    ((value[..., :3] - target[..., :3]).abs().mean(-1) * alpha).sum()
                    / alpha.sum().clamp_min(1)
                )
                scores[route] = metrics
            target_views = []
            base_views = []
            for cam in novel:
                for value, container in ((target, target_views), (field, base_views)):
                    view, alpha = pipeline.render_field(
                        value, *cam, side=64, steps=48, return_alpha=True
                    )
                    container.append(torch.cat((view[0], alpha[0, ..., None]), -1))
            target_views = torch.stack(target_views)
            base_views = torch.stack(base_views)
            view_scores = {
                "generator": view_score(pred_views, target_views),
                "baseline": view_score(base_views, target_views),
                "shuffled_coordinates": view_score(pred_views.roll(1, 0), target_views),
            }
            rows.append(dict(group=group, name=name, voxel=scores, views=view_scores))
            print(
                label,
                cohort,
                name,
                "view",
                round(view_scores["generator"]["silhouette_iou"], 3),
                "voxel",
                {k: round(v["iou"], 3) for k, v in scores.items()},
                flush=True,
            )
            if cohort == "held_out" and index == 0:
                from novel_view_visual_report import write_latent_demo
                demo_cameras = next(iter(spatial_adapters.values())).cameras if spatial_adapters else CAMERA_SET
                example_latents=generate(generator,source,demo_cameras)[0]
                example_images=generator.render(example_latents)
                write_latent_demo(label,example_latents,example_images)
            if cohort != "seen" and (index < 4 or not (modes or spatial)):
                panel = torch.cat(
                    [
                        torch.cat([v[..., :3].flip(0) for v in row], dim=1)
                        for row in (target_views, base_views, pred_views)
                    ],
                    dim=0,
                )
                filename = f"{label}-{cohort}-{index}.webp"
                Image.fromarray(pipeline.quantize(panel).cpu().numpy()).save(
                    OUT / filename, lossless=True
                )
                source_file=f"{label}-{cohort}-{index}-source.webp"
                Image.fromarray(pipeline.quantize(source[0].flip(0)).cpu().numpy()).save(OUT/source_file,lossless=True)
                gallery.append(dict(name=name, filename=filename, source=source_file))
        result["cohorts"][cohort] = dict(
            rows=rows,
            voxel=average([r["voxel"] for r in rows]),
            views=average([r["views"] for r in rows]),
        )
    write_json(OUT / f"{label}-scores.json", result)
    from novel_view_visual_report import write_generator_weight_maps
    write_generator_weight_maps(generator.state_dict(), result["generator"])
    write_report(label, result, gallery)
    held = result["cohorts"]["held_out"]
    fresh = result["cohorts"]["fresh"]
    body = f"Off-grid view silhouette IoU {held['views']['generator']['silhouette_iou']:.1%} versus {held['views']['baseline']['silhouette_iou']:.1%} from the accepted voxel model. "
    for mode in (*modes, *(f"spatial-{mode}" for mode in spatial)):
        body += f"{mode}: held-out voxel IoU {held['voxel'][mode]['iou']:.1%}, fresh {fresh['voxel'][mode]['iou']:.1%}. "
    if "timing_ms" in result:
        body += f"Six latents {result['timing_ms']['six_latents']:.1f} ms; six decoded candidate images {result['timing_ms']['six_images']:.1f} ms. "
    body += f"<a href='../../radiance-fields-experiments/data/experiment/novel-view/{label}.html'>Scores and visual comparisons</a>."
    update(label, body)
    candidate_routes = (*modes, *(f"spatial-{mode}" for mode in spatial))
    measured = held["voxel"][
        (
            max(candidate_routes, key=lambda key: held["voxel"][key]["iou"])
            if candidate_routes
            else "baseline"
        )
    ]
    append(
        dict(
            event="diagnostic",
            description=label,
            checkpoint_sha256=record["checkpoint_sha256"],
            status=body.split("<a")[0],
            metrics=dict(
                image_voxel_iou=measured["iou"],
                image_voxel_precision=measured["precision"],
                orbit_iou=measured["orbit_iou"],
                worst_views_iou=measured["worst_views_iou"],
            ),
            evidence=result["cohorts"],
        )
    )
    if candidate_routes:
        selected = max(candidate_routes, key=lambda key: held["voxel"][key]["iou"])
        del parent, generator, adapters, spatial_adapters
        torch.cuda.empty_cache()
        from novel_view_standard_report import main as standard_report
        standard_report(selected, label)


def write_report(label, result, gallery):
    rows = []
    for cohort, values in result["cohorts"].items():
        for route, m in values["voxel"].items():
            cells = "".join(
                f"<td>{m[k]:.2%}</td>"
                for k in (
                    "iou",
                    "precision",
                    "recall",
                    "orbit_iou",
                    "worst_views_iou",
                    "voxel_rgb_mae",
                )
            )
            rows.append(f"<tr><td>{cohort}</td><td>{route}</td>{cells}</tr>")
    views = []
    for cohort, values in result["cohorts"].items():
        for route, m in values.get("views", {}).items():
            cells = "".join(
                f"<td>{m[k]:.2%}</td>"
                for k in ("silhouette_iou", "rgb_mae", "foreground_mae")
            )
            views.append(f"<tr><td>{cohort}</td><td>{route}</td>{cells}</tr>")
    pictures = []
    for item in gallery:
        path = OUT / item["filename"]
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        pictures.append(
            f'<figure><img data-report-asset="{escape(item["filename"])}" src="data:image/webp;base64,{encoded}" alt="Novel view comparison"><figcaption>{escape(item["name"])}</figcaption></figure>'
        )
    view_section = (
        (
            "<h2>Novel views</h2><table><tr><th>Cohort</th><th>Route</th><th>Silhouette IoU ↑</th><th>RGB MAE ↓</th><th>Foreground MAE ↓</th></tr>"
            + "".join(views)
            + "</table>"
        )
        if views
        else ""
    )
    gallery_section = (
        (
            "<p>Each image shows target views, accepted voxel model renders, and generated views in successive rows.</p>"
            + "".join(pictures)
        )
        if pictures
        else ""
    )
    calibration = ""
    if result.get("selected"):
        calibration = (
            "<p>Selected residual strengths trained on seen scenes. "
            + ", ".join(f"{escape(k)} × {v:g}" for k, v in result["selected"].items())
            + ".</p>"
        )
    timing = ""
    if result.get("timing_ms"):
        t = result["timing_ms"]
        timing = f'<p>Six candidate latents {t["six_latents"]:.2f} ms, six decoded images {t["six_images"]:.2f} ms, parent voxel inference {t["baseline_voxel"]:.2f} ms on the host RTX 4060.</p>'
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(label)}</title>
<style>body{{font:16px system-ui;max-width:1000px;margin:32px auto;padding:0 20px;background:#f5f7f6}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{border-bottom:1px solid #ddd;padding:8px;text-align:left}}img{{width:100%;max-width:576px;image-rendering:pixelated}}figure{{display:inline-block;width:45%;margin:1%}}.scroll{{overflow:auto}}</style>
<main><h1>{escape(label)}</h1><p>Generator weights {result["generator_bytes"]/1e6:.1f} MB. Source camera fixed at canonical ISO. The voxel decoder is frozen.</p>{timing}{calibration}
<h2>Voxel pipeline</h2><div class="scroll"><table><tr><th>Cohort</th><th>Route</th><th>IoU ↑</th><th>Precision ↑</th><th>Recall ↑</th><th>Orbit IoU ↑</th><th>Worst 3 ↑</th><th>RGB MAE ↓</th></tr>{"".join(rows)}</table></div>
{view_section}{gallery_section}<p><a href="{label}-scores.json">Per-scene scores</a></p></main></html>"""
    (OUT / f"{label}.html").write_text(page)
    # The user's live report retains the standard architecture/baseline format.
    from novel_view_visual_report import publish_latest
    publish_latest(label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cache", "fit", "evaluate"))
    parser.add_argument("--mode", choices=MODES, default="rgb")
    parser.add_argument("--modes", nargs="*", choices=EVAL_MODES, default=[])
    parser.add_argument(
        "--spatial",
        nargs="*",
        choices=("control", "rgb", "latent", "rgb-delta", "latent-attention"),
        default=[],
    )
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--rate", type=float, default=0.0005)
    parser.add_argument("--label", default="novel-view-v1")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    if args.action == "cache":
        cache_generated()
    elif args.action == "fit":
        fit(args.mode, args.steps, args.rate)
    else:
        evaluate(args.label, args.modes, args.spatial)


if __name__ == "__main__":
    main()
