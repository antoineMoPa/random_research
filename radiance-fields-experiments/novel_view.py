"""Coordinate-conditioned novel views and frozen-decoder fusion experiments.

All images follow the canonical radiance raster convention (NHWC, bottom-up).
The predicted per-camera latent is a 16x8x8 grid, 2 KiB in FP16.
"""

import argparse
from html import escape
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image

from daytime_image_teacher import build_model, pipeline
from rolling_experiment import BASELINE, DATA, append
from rolling_orbit import CAMERAS, fresh_examples, source_image
from opacity_calibration import held_out_examples
from raster_cache import load_rasters, pack, release_raw

OUT = DATA / "experiment" / "novel-view"
CACHE = DATA / ".rolling-novel-cache"
TASK = (
    DATA.parent.parent
    / ".moontasks/3d-latents-820e51da-3ab9-413b-b4e7-d3aefe47b707/update.html"
)
VIEWS = CAMERAS + ((0, 90), (0, -90))
FUSION_VIEWS = (0, 2, 4, 6, 12, 13)
SEED = 20261223


def write_json(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2))
    pending.replace(path)


def dashboard():
    view_rows = []
    voxel_rows = []
    prefix = "../../radiance-fields-experiments/data/experiment/novel-view/"
    for path in sorted(OUT.glob("*-scores.json"), key=lambda p: p.stat().st_mtime):
        value = json.loads(path.read_text())
        cohorts = value.get("cohorts", {})
        held = cohorts.get("held_out", {})
        fresh = cohorts.get("fresh", {})
        label = value.get("label", path.name.removesuffix("-scores.json"))
        if label.startswith("novel-view-v") and "generator" in held.get("views", {}):
            view = held["views"]["generator"]
            new = fresh["views"]["generator"]
            view_rows.append(
                f'<tr><td><a href="{prefix}{escape(label)}.html">{escape(label)}</a></td><td>{value["generator_bytes"]/1e6:.1f} MB</td><td>{view["silhouette_iou"]:.1%}</td><td>{view["foreground_mae"]:.1%}</td><td>{new["silhouette_iou"]:.1%}</td></tr>'
            )
        if "baseline" not in held.get("voxel", {}):
            continue
        reference = held["voxel"]["baseline"]["iou"]
        for route, score in held["voxel"].items():
            if route == "baseline":
                continue
            delta = 100 * (score["iou"] - reference)
            voxel_rows.append(
                f'<tr><td><a href="{prefix}{escape(label)}.html">{escape(label)}</a></td><td>{escape(route)}</td><td>{score["iou"]:.1%}</td><td>{delta:+.1f} pp</td><td>{fresh["voxel"][route]["iou"]:.1%}</td><td>{score["orbit_iou"]:.1%}</td></tr>'
            )
    view_table = (
        (
            '<h2>Novel-view generator</h2><div class="scroll"><table><tr><th>Run</th><th>Size</th><th>Held silhouette</th><th>Foreground error</th><th>Fresh silhouette</th></tr>'
            + "".join(view_rows)
            + "</table></div>"
        )
        if view_rows
        else ""
    )
    voxel_table = (
        (
            '<h2>Voxel pipeline</h2><p>Accepted control: 29.7% held-out IoU, 21.7% fresh IoU, 69.8% held-out orbit IoU.</p><div class="scroll"><table><tr><th>Run</th><th>Fusion</th><th>Held IoU</th><th>Change</th><th>Fresh IoU</th><th>Orbit IoU</th></tr>'
            + "".join(voxel_rows)
            + "</table></div>"
        )
        if voxel_rows
        else ""
    )
    storage_table = ""
    storage_path = OUT / "candidate-storage.json"
    quantized_paths = [path for path in (OUT / "spatial-latent-quantization-scores.json", OUT / "spatial-latent-attention-quantization-scores.json") if path.exists()]
    quantized_path = max(quantized_paths, key=lambda path:path.stat().st_mtime) if quantized_paths else None
    if storage_path.exists():
        storage = json.loads(storage_path.read_text())
        storage_table = f'<h2>Candidate storage</h2><p>Raw RGBA {storage["rgba_bytes_per_view"]:,} bytes per view, sampled lossless WebP {storage["sample_mean_lossless_webp_bytes"]:,.0f} bytes, FP16 latent {storage["latent_bytes_per_view"]:,} bytes.</p>'
        quantization = (
            json.loads(quantized_path.read_text()) if quantized_path else {}
        )
        if quantization.get("cohorts", {}).get("held_out"):
            quantized = quantization["cohorts"]["held_out"]
            storage_table += (
                f'<p>Latest {escape(quantization["mode"])} quantization result, generator {escape(quantization["generator"][:12])}.</p>'
                '<div class="scroll"><table><tr><th>Latent representation</th><th>Bytes per view</th><th>Voxel IoU</th></tr>'
                + "".join(
                    f'<tr><td>{key}</td><td>{quantized["mean_bytes_per_view"][key]:.0f}</td><td>{quantized["summary"][key]["iou"]:.2%}</td></tr>'
                    for key in ("fp16", "int8", "int4")
                )
                + "</table></div>"
            )
    accepted_path = BASELINE / "novel-view/provenance.json"
    accepted = ""
    if accepted_path.exists():
        info = json.loads(accepted_path.read_text())
        metrics = info["gate"]["current_orbit"]["held_out"]["clean"]
        accepted = f' Current accepted local model {escape(info["mode"])} has {metrics["iou"]:.2%} held-out voxel IoU and {metrics["orbit_iou"]:.2%} orbit IoU. <a href="../../radiance-fields-experiments/data/baseline/novel-view/index.html">Accepted model report</a>.'
    return (
        '<div class="summary"><strong>Last updated '
        + time.strftime("%H:%M local")
        + "</strong> · Live experiment results. <a href=\"../../radiance-fields-experiments/data/latest.html\">Open latest standard report</a>."
        + accepted
        + "</div>"
        + view_table
        + voxel_table
        + storage_table
    )


def update(title, body):
    page = TASK.read_text()
    end = "<!-- novel-view-updates -->"
    start_summary = "<!-- novel-view-summary-start -->"
    end_summary = "<!-- novel-view-summary-end -->"
    if end not in page:
        page = page.replace(
            "<main>",
            "<main><h1>December 23 · Novel-view research</h1>"
            "<p>Five-hour window, 07:51–12:51 local time. Experiments use the accepted voxel decoder and shared training corpus.</p>"
            + end
            + "<hr>",
            1,
        )
    if start_summary in page:
        start = page.index(start_summary)
        finish = page.index(end_summary, start) + len(end_summary)
        page = page[:start] + start_summary + dashboard() + end_summary + page[finish:]
    else:
        position = page.index("<section>", page.index("<main>"))
        page = (
            page[:position]
            + start_summary
            + dashboard()
            + end_summary
            + "<h2>Experiment notes</h2>"
            + page[position:]
        )
    from novel_view_visual_report import dashboard_visuals
    start_visuals = "<!-- novel-view-visuals-start -->"
    end_visuals = "<!-- novel-view-visuals-end -->"
    visuals = start_visuals + dashboard_visuals() + end_visuals
    if start_visuals in page:
        start = page.index(start_visuals)
        finish = page.index(end_visuals, start) + len(end_visuals)
        page = page[:start] + visuals + page[finish:]
    else:
        page = page.replace(end_summary, end_summary + visuals, 1)
    page = page.replace(
        end,
        f'<section><h2>{escape(title)}</h2><p class="muted">{time.strftime("%H:%M local")}</p><p>{body}</p></section>'
        + end,
        1,
    )
    pending = TASK.with_suffix(".pending")
    pending.write_text(page)
    pending.replace(TASK)


def pose(cameras, device):
    angles = torch.tensor(cameras, device=device, dtype=torch.float32).deg2rad()
    yaw, pitch = angles.unbind(-1)
    return torch.stack(
        (
            yaw.sin(),
            yaw.cos(),
            pitch.sin(),
            pitch.cos(),
            (yaw * 2).sin(),
            (yaw * 2).cos(),
            (pitch * 2).sin(),
            (pitch * 2).cos(),
        ),
        -1,
    )


class ViewGenerator(nn.Module):
    def __init__(
        self, pose_film=False, geometric=False, composite=False, source_pose=False, pixel_lift=False
    ):
        super().__init__()
        self.pose_film = pose_film
        self.geometric = geometric
        self.composite = composite
        self.source_pose = source_pose
        self.pixel_lift = pixel_lift
        if pixel_lift and not geometric:
            raise ValueError("Pixel-aligned features require the world-grid branch")
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(4096, 2048),
            nn.LayerNorm(2048),
            nn.SiLU(),
        )
        self.condition = nn.Sequential(
            nn.Linear(2056, 2048),
            nn.LayerNorm(2048),
            nn.SiLU(),
            nn.Linear(2048, 1024),
            nn.Unflatten(1, (16, 8, 8)),
        )
        if pose_film:
            self.camera_film = nn.Sequential(
                nn.Linear(8, 128), nn.SiLU(), nn.Linear(128, 4096)
            )
            nn.init.zeros_(self.camera_film[-1].weight)
            nn.init.zeros_(self.camera_film[-1].bias)
        if source_pose:
            self.source_film = nn.Sequential(
                nn.Linear(8, 128), nn.SiLU(), nn.Linear(128, 4096)
            )
            nn.init.zeros_(self.source_film[-1].weight)
            nn.init.zeros_(self.source_film[-1].bias)
        if geometric:
            self.world_grid = nn.Sequential(
                nn.Linear(2048, 2048),
                nn.SiLU(),
                nn.Unflatten(1, (4, 8, 8, 8)),
                nn.ConvTranspose3d(4, 32, 4, 2, 1),
                nn.SiLU(),
                nn.Conv3d(32, 16, 3, padding=1),
                nn.SiLU(),
            )
            self.world_project = nn.Sequential(
                nn.Conv2d(16 * 16, 64, 1), nn.SiLU(), nn.Conv2d(64, 16, 1)
            )
            nn.init.zeros_(self.world_project[-1].weight)
            nn.init.zeros_(self.world_project[-1].bias)
        if pixel_lift:
            self.world_lift = nn.Sequential(nn.Conv3d(80, 32, 1), nn.SiLU(), nn.Conv3d(32, 16, 1))
            nn.init.zeros_(self.world_lift[-1].weight)
            nn.init.zeros_(self.world_lift[-1].bias)
        self.decoder = nn.Sequential(
            nn.Conv2d(16, 128, 3, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(128, 96, 4, 2, 1),
            nn.SiLU(),
            nn.ConvTranspose2d(96, 64, 4, 2, 1),
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(32, 4, 3, padding=1),
        )

    def encode_source(self, image, source_coordinates=None):
        features = self.encoder(
            (image - image.new_tensor(pipeline.BACKGROUND)).movedim(-1, 1)
        )
        if self.source_pose:
            if source_coordinates is None:
                source_coordinates = pose([pipeline.ISO], image.device).expand(
                    len(image), -1
                )
            scale, bias = self.source_film(source_coordinates).chunk(2, -1)
            features = features * (1 + scale) + bias
        return features

    def world_features(self, features, image, source_coordinates=None):
        world = self.world_grid(features)
        if not self.pixel_lift:
            return world
        if source_coordinates is None:
            source_coordinates = pose([pipeline.ISO], image.device).expand(len(image), -1)
        # Lift spatial source features into the learned world grid. The global
        # grid supplies depth context, while the source retains local appearance.
        local = self.encoder[:4]((image - image.new_tensor(pipeline.BACKGROUND)).movedim(-1, 1))
        sy, cy, sp, cp = source_coordinates[:, :4].unbind(1)
        right = torch.stack((cy, torch.zeros_like(sy), -sy), -1)
        up = torch.stack((-sy * sp, cp, -cy * sp), -1)
        axis = torch.linspace(-1, 1, 16, device=image.device)
        xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
        uv = torch.stack((torch.einsum("nc,bc->bn", xyz, right), torch.einsum("nc,bc->bn", xyz, up)), -1) / 1.08
        lifted = F.grid_sample(local.float(), uv[:, :, None], align_corners=False).reshape(len(image), 64, 16, 16, 16)
        return world + self.world_lift(torch.cat((world, lifted), 1))

    def project_world(self, world, coordinates):
        # Camera convention matches radiance_cycle.core.ray_samples. A volume is
        # decoded once from source features and sampled along the target's rays.
        sy, cy, sp, cp = coordinates[:, :4].unbind(1)
        zero = torch.zeros_like(sy)
        right = torch.stack((cy, zero, -sy), -1)
        up = torch.stack((-sy * sp, cp, -cy * sp), -1)
        forward = torch.stack((-sy * cp, -sp, -cy * cp), -1)
        plane = (
            torch.arange(8, device=world.device, dtype=torch.float32) + 0.5
        ) * 2 / 8 - 1
        plane = plane * 1.08
        depth = torch.linspace(-math.sqrt(3), math.sqrt(3), 16, device=world.device)
        v, u, d = torch.meshgrid(plane, plane, depth, indexing="ij")
        xyz = (
            u[None, ..., None] * right[:, None, None, None]
            + v[None, ..., None] * up[:, None, None, None]
            + d[None, ..., None] * forward[:, None, None, None]
        )
        sampled = F.grid_sample(world.float(), xyz[..., [2, 1, 0]], align_corners=True)
        rays = sampled.permute(0, 1, 4, 2, 3).flatten(1, 2)
        return self.world_project(rays)

    def condition_features(self, features, coordinates, world=None):
        original = features
        if self.pose_film:
            scale, bias = self.camera_film(coordinates).chunk(2, -1)
            features = features * (1 + scale) + bias
        latent = self.condition(torch.cat((features, coordinates), -1))
        if self.geometric:
            if world is None:
                world = self.world_grid(original)
            latent = latent + self.project_world(world, coordinates)
        return latent

    def latent(self, image, coordinates, source_coordinates=None):
        features = self.encode_source(image, source_coordinates)
        world = self.world_features(features, image, source_coordinates) if self.geometric else None
        return self.condition_features(features, coordinates, world)

    def render(self, latent):
        rgba = self.decoder(latent).float().sigmoid().movedim(1, -1)
        if self.composite:
            alpha = rgba[..., 3:]
            rgba = torch.cat(
                (
                    rgba[..., :3] * alpha
                    + rgba.new_tensor(pipeline.BACKGROUND) * (1 - alpha),
                    alpha,
                ),
                -1,
            )
        return rgba

    def forward(self, image, coordinates, source_coordinates=None):
        return self.render(self.latent(image, coordinates, source_coordinates))


def load_parent(device="cuda"):
    record = json.loads((BASELINE / "provenance.json").read_text())
    checkpoint = BASELINE / record["checkpoint"]
    assert pipeline.training.digest(checkpoint) == record["checkpoint_sha256"]
    model = build_model(record["latent_dim"], variant=record["architecture"]["variant"])
    model.load_state_dict(
        torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")[
            "state"
        ],
        assign=True,
    )
    return model.to(device).eval().requires_grad_(False), record


@torch.no_grad()
def prepare(include_codes=False):
    CACHE.mkdir(exist_ok=True)
    corpus, _, dataset, _ = pipeline.scenes.data.expanded_corpus()
    pairs = pipeline.fields.pairing(corpus.specs)
    quads = pipeline.scenes.groups_of_four(pairs, round((len(corpus) + len(pairs)) / 3))
    total = len(corpus) + len(pairs) + len(quads)
    record = json.loads((BASELINE / "provenance.json").read_text())
    digest = pipeline.training.digest(dataset)
    assert digest == record["dataset_sha256"] and total == record["training_entries"]
    metadata = dict(
        dataset_sha256=digest,
        parent=record["checkpoint_sha256"],
        views=VIEWS,
        total=total,
    )
    marker = CACHE / "metadata.json"
    if marker.exists():
        assert json.loads(marker.read_text()) == json.loads(json.dumps(metadata))
    else:
        write_json(marker, metadata)
    if (CACHE / "rasters-packed.json").is_file():
        if include_codes:
            rebuild_parent_codes(record)
        return
    if not all((CACHE / f"{key}.npy").exists() for key in ("source", "views")):
        (CACHE / "ready.npy").unlink(missing_ok=True)
    source = np.lib.format.open_memmap(
        CACHE / "source.npy",
        mode="r+" if (CACHE / "source.npy").exists() else "w+",
        dtype="uint8",
        shape=(total, 64, 64, 3),
    )
    views = np.lib.format.open_memmap(
        CACHE / "views.npy",
        mode="r+" if (CACHE / "views.npy").exists() else "w+",
        dtype="uint8",
        shape=(total, len(VIEWS), 64, 64, 4),
    )
    ready = np.lib.format.open_memmap(
        CACHE / "ready.npy",
        mode="r+" if (CACHE / "ready.npy").exists() else "w+",
        dtype="uint8",
        shape=(total,),
    )

    def sparse(index):
        return pipeline.fields.sparse(corpus.target("field", index).cuda())

    # Interleave scene types so a partial cache is representative and useful.
    groups = [
        np.arange(len(corpus)),
        np.arange(len(corpus), len(corpus) + len(pairs)),
        np.arange(len(corpus) + len(pairs), total),
    ]
    rng = np.random.default_rng(SEED)
    order = np.concatenate([rng.permutation(group) for group in groups])
    rng.shuffle(order)
    order = order[ready[order] == 0]
    limit = int(os.environ.get("NOVEL_CACHE_LIMIT", total))
    for start in range(0, min(len(order), limit), 8):
        ids = order[start : min(start + 8, limit)]
        fields, originals = [], []
        for index in ids:
            if index < len(corpus):
                batch = corpus.batch([int(index)], ("field", "image"))
                fields.append(batch["field"][0].cuda())
                originals.append(batch["image"][0].cuda())
            elif index < len(corpus) + len(pairs):
                left, right, angle = pairs[index - len(corpus)]
                fields.append(
                    pipeline.fields.compose(sparse(left), sparse(right), angle)
                )
                originals.append(None)
            else:
                members, angle = quads[index - len(corpus) - len(pairs)]
                fields.append(
                    pipeline.scenes.four_object_scene(
                        [sparse(member) for member in members], angle
                    )
                )
                originals.append(None)
        field = torch.stack(fields)
        rgb = pipeline.render_field(field, *pipeline.ISO, side=64)
        for i, original in enumerate(originals):
            if original is not None:
                rgb[i] = original
        pixels = pipeline.quantize(rgb)
        source[ids] = pixels.cpu().numpy()
        for j, camera in enumerate(VIEWS):
            rgb, alpha = pipeline.render_field(
                field, *camera, side=64, steps=48, return_alpha=True
            )
            views[ids, j] = (
                pipeline.quantize(torch.cat((rgb, alpha[..., None]), -1)).cpu().numpy()
            )
        ready[ids] = 1
        if start % 128 == 0:
            source.flush()
            views.flush()
            ready.flush()
            print("Cache", int(ready.sum()), "/", total, flush=True)
    source.flush()
    views.flush()
    ready.flush()
    print("Cache ready", int(ready.sum()), flush=True)
    if ready.all():
        del source, views
        pack(CACHE)
        release_raw(CACHE)
    if include_codes:
        rebuild_parent_codes(record)


def prepare_mesh_views():
    """Retain the six original mesh-raster targets for single-object training."""
    corpus, _, dataset, _ = pipeline.scenes.data.expanded_corpus()
    record = json.loads((BASELINE / "provenance.json").read_text())
    assert pipeline.training.digest(dataset) == record["dataset_sha256"]
    path = CACHE / "mesh-views.npy"
    images = np.lib.format.open_memmap(
        path, mode="w+", dtype="uint8", shape=(len(corpus), 6, 64, 64, 4)
    )
    # Dataset atlas order: -X,+X,-Y,+Y,-Z,+Z; candidate order: +Z,+X,-Z,-X,+Y,-Y.
    order = (5, 1, 4, 0, 3, 2)
    for start in range(0, len(corpus), 32):
        batch = corpus.batch(
            range(start, min(start + 32, len(corpus))), ("multiview",)
        )["multiview"]
        views = (
            batch.reshape(-1, 2, 64, 3, 64, 3)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(-1, 6, 64, 64, 3)[:, order]
        )
        pixels = pipeline.quantize(views)
        bg = pipeline.quantize(views.new_tensor(pipeline.BACKGROUND))
        alpha = (pixels != bg).any(-1, keepdim=True).byte() * 255
        images[start : start + len(batch)] = torch.cat((pixels, alpha), -1).numpy()
        if start % 1024 == 0:
            print("Mesh target cache", start, "/", len(corpus), flush=True)
    images.flush()
    write_json(
        CACHE / "mesh-views.json",
        dict(
            dataset_sha256=record["dataset_sha256"],
            rows=len(corpus),
            views=[VIEWS[i] for i in FUSION_VIEWS],
        ),
    )


def view_loss(prediction, target, detail=0.0, overlap=0.0):
    alpha = target[..., 3]
    rgb = (prediction[..., :3] - target[..., :3]).abs().mean(-1)
    error = (rgb * (1 + 4 * alpha)).mean() + 0.25 * F.binary_cross_entropy(
        prediction[..., 3].clamp(1e-5, 1 - 1e-5), alpha
    )
    if detail:
        error = error + detail * sum(
            (prediction.diff(dim=i) - target.diff(dim=i)).abs().mean() for i in (1, 2)
        )
    if overlap:
        pred = prediction[..., 3]
        error = (
            error
            + overlap
            * (
                1
                - (2 * (pred * alpha).sum((1, 2)) + 1)
                / (pred.sum((1, 2)) + alpha.sum((1, 2)) + 1)
            ).mean()
        )
    return error


def arrays(include_codes=True):
    source, views = (load_rasters(CACHE, key) for key in ("source", "views"))
    ready = np.load(CACHE / "ready.npy", mmap_mode="r")
    codes = None
    if include_codes:
        path = CACHE / "codes.npy"
        marker = CACHE / "codes-ready.npy"
        if not path.exists() or (marker.exists() and np.any(ready > np.load(marker, mmap_mode="r"))):
            print("Rebuilding optional parent-code cache", flush=True)
            prepare(include_codes=True)
        codes = np.load(path, mmap_mode="r")
        if marker.exists() and np.any(ready > np.load(marker, mmap_mode="r")):
            raise RuntimeError("Parent-code cache is incomplete; finish novel_view.py prepare")
    return source, views, codes, ready


class TargetRows:
    def __init__(self):
        self.corpus, _, dataset, _ = pipeline.scenes.data.expanded_corpus()
        self.pairs = pipeline.fields.pairing(self.corpus.specs)
        self.quads = pipeline.scenes.groups_of_four(
            self.pairs, round((len(self.corpus) + len(self.pairs)) / 3)
        )
        self.digest = pipeline.training.digest(dataset)

    def sparse(self, index):
        return pipeline.fields.sparse(self.corpus.target("field", index).cuda())

    def row(self, index):
        if index < len(self.corpus):
            return self.corpus.target("field", index).cuda()
        index -= len(self.corpus)
        if index < len(self.pairs):
            a, b, angle = self.pairs[index]
            return pipeline.fields.compose(self.sparse(a), self.sparse(b), angle)
        members, angle = self.quads[index - len(self.pairs)]
        return pipeline.scenes.four_object_scene(
            [self.sparse(i) for i in members], angle
        )


@torch.no_grad()
def rebuild_parent_codes(record):
    """Re-create only the optional legacy latent cache from packed RGB rows."""
    source = load_rasters(CACHE, "source")
    ready = np.load(CACHE / "ready.npy", mmap_mode="r")
    path = CACHE / "codes.npy"
    marker = CACHE / "codes-ready.npy"
    if not path.exists():
        np.save(marker, np.zeros(len(ready), dtype="uint8"))
    elif not marker.exists():
        np.save(marker, np.asarray(ready))
    codes = np.lib.format.open_memmap(path, mode="r+" if path.exists() else "w+",
                                      dtype="float16", shape=(len(ready), 2, record["latent_dim"]))
    complete = np.load(marker, mmap_mode="r+")
    order = np.flatnonzero(ready > complete)
    if not len(order):
        return
    np.random.default_rng(SEED).shuffle(order)
    rows, (model, _) = TargetRows(), load_parent()
    limit = min(len(order), int(os.environ.get("NOVEL_CACHE_LIMIT", len(order))))
    for start in range(0, limit, 8):
        ids = order[start:min(start+8, limit)]
        fields = torch.stack([rows.row(int(index)) for index in ids])
        pixels = torch.from_numpy(source[ids]).cuda()
        bg = pixels.new_tensor(pipeline.BACKGROUND, dtype=torch.float32)
        rgb = torch.where((pixels == pipeline.quantize(bg)).all(-1, keepdim=True),
                          bg, pixels.float() / 255)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            codes[ids, 0] = model.image_code(rgb).half().cpu().numpy()
            codes[ids, 1] = model.encode(fields).half().cpu().numpy()
        complete[ids] = 1
        if start % 128 == 0:
            codes.flush()
            complete.flush()
            print("Parent codes", int(complete.sum()), "/", len(ready), flush=True)
    codes.flush()
    complete.flush()


def fit(
    steps,
    resume=False,
    detail=0.0,
    rate=0.0006,
    pose_film=False,
    overlap=0.0,
    geometric=False,
    online_every=0,
    composite=False,
    mesh_every=0,
    background_recipe="dark",
    source_pose=False,
    source_every=0,
    pixel_lift=False,
    identity_every=0,
):
    src, targets, _, ready = arrays(include_codes=False)
    ids = np.flatnonzero(ready)
    rng = np.random.default_rng(SEED if not resume else SEED + 1)
    path = OUT / "generator.pt"
    previous = (
        torch.load(path, weights_only=True, map_location="cpu") if resume else None
    )
    pose_film = pose_film or bool(previous and previous.get("pose_film"))
    geometric = geometric or bool(previous and previous.get("geometric"))
    composite = composite or bool(previous and previous.get("composite"))
    source_pose = source_pose or bool(previous and previous.get("source_pose"))
    pixel_lift = pixel_lift or bool(previous and previous.get("pixel_lift"))
    geometric = geometric or pixel_lift
    if source_every and not source_pose:
        raise ValueError(
            "Random source camera training requires source-pose conditioning"
        )
    model = ViewGenerator(pose_film, geometric, composite, source_pose, pixel_lift).cuda()
    if previous:
        missing, unexpected = model.load_state_dict(previous["state"], strict=False)
        assert not unexpected and all(
            key.startswith(
                ("camera_film.", "world_grid.", "world_project.", "source_film.", "world_lift.")
            )
            for key in missing
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=rate * 0.1
    )
    coordinates = pose(VIEWS, "cuda")
    noise_rng = torch.Generator(device="cuda").manual_seed(SEED + 17)
    rows = TargetRows() if online_every else None
    if mesh_every and not (CACHE / "mesh-views.npy").exists():
        prepare_mesh_views()
    mesh = np.load(CACHE / "mesh-views.npy", mmap_mode="r") if mesh_every else None
    # The uint8 raster cache fits on the host 4060 when enough VRAM is free.
    # Otherwise use bounded disk-backed batches, preserving the same samples.
    gpu_cache = (
        isinstance(src, np.ndarray) and isinstance(targets, np.ndarray) and
        src.nbytes + targets.nbytes < torch.cuda.mem_get_info()[0] - 1200 * 1024**2
    )
    if gpu_cache:
        src = torch.from_numpy(src).cuda()
        targets = torch.from_numpy(targets).cuda()
        print("Using GPU uint8 raster cache", flush=True)
    started = time.time()
    history = []
    for step in range(1, steps + 1):
        online = online_every and step % online_every == 0
        mesh_step = mesh_every and step % mesh_every == 0 and not online
        batch = rng.choice(len(mesh) if mesh_step else ids, 8 if online else 32)
        cameras = rng.integers(len(VIEWS), size=len(batch))
        source = (
            src[batch] if gpu_cache else torch.from_numpy(src[batch]).cuda()
        ).float() / 255
        if online:
            camera = (float(rng.uniform(0, 360)), float(rng.uniform(-75, 75)))
            with torch.no_grad():
                field = torch.stack([rows.row(int(i)) for i in batch])
                rgb, alpha = pipeline.render_field(
                    field, *camera, side=64, steps=48, return_alpha=True
                )
                target = torch.cat((rgb, alpha[..., None]), -1)
            selected_pose = pose([camera], "cuda").expand(len(batch), -1)
        elif mesh_step:
            mesh_cameras = rng.integers(6, size=len(batch))
            target = torch.from_numpy(mesh[batch, mesh_cameras]).cuda().float() / 255
            selected_pose = coordinates[np.asarray(FUSION_VIEWS)[mesh_cameras]]
        else:
            target = (
                targets[batch, cameras]
                if gpu_cache
                else torch.from_numpy(targets[batch, cameras]).cuda()
            ).float() / 255
            selected_pose = coordinates[cameras]
        source_coordinates = None
        if source_every and step % source_every == 0 and not online and not mesh_step:
            source_cameras = rng.integers(len(VIEWS), size=len(batch))
            source = (
                targets[batch, source_cameras]
                if gpu_cache
                else torch.from_numpy(targets[batch, source_cameras]).cuda()
            )[..., :3].float() / 255
            source_coordinates = coordinates[source_cameras]
        # Reconstruct the observed camera periodically to preserve measured holes and color.
        if identity_every and step % identity_every == 0 and not online and not mesh_step:
            background = pipeline.quantize(source.new_tensor(pipeline.BACKGROUND))
            foreground = (pipeline.quantize(source) != background).any(-1, keepdim=True).float()
            target = torch.cat((source, foreground), -1)
            selected_pose = source_coordinates if source_coordinates is not None else pose([pipeline.ISO], "cuda").expand(len(batch), -1)
        # Match the accepted model's noisy-background training.
        bg = source.new_tensor(pipeline.BACKGROUND)
        if background_recipe != "dark":
            source = pipeline.noisy_background(
                source,
                bg,
                pipeline.quantize(bg),
                0.5,
                0.1,
                noise_rng,
                diverse=background_recipe == "diverse",
            )
        elif step % 2:
            matte = (source - pipeline.quantize(bg).float() / 255).abs().amax(
                -1, keepdim=True
            ) < 0.001
            source = torch.where(
                matte, (bg + 0.1 * torch.randn_like(source)).clamp(0, 1), source
            )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(source, selected_pose, source_coordinates)
        loss = view_loss(prediction, target, detail, overlap)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 200 == 0 or step == steps:
            history.append(
                dict(step=step, loss=float(loss), seconds=time.time() - started)
            )
            print("View step", step, "/", steps, history[-1], flush=True)
        if step % 1000 == 0 or step == steps:
            pending = path.with_suffix(".pending")
            torch.save(
                dict(
                    state=model.state_dict(),
                    steps=step,
                    history=history,
                    detail=detail,
                    rate=rate,
                    pose_film=pose_film,
                    overlap=overlap,
                    geometric=geometric,
                    online_every=online_every,
                    composite=composite,
                    mesh_every=mesh_every,
                    background_recipe=background_recipe,
                    source_pose=source_pose,
                    source_every=source_every,
                    pixel_lift=pixel_lift,
                    identity_every=identity_every,
                ),
                pending,
            )
            pending.replace(path)
    training = dict(
        parameters=sum(p.numel() for p in model.parameters()),
        checkpoint_bytes=path.stat().st_size,
        training_rows=len(ids),
        history=history,
        detail=detail,
        rate=rate,
        pose_film=pose_film,
        overlap=overlap,
        geometric=geometric,
        online_every=online_every,
        composite=composite,
        mesh_every=mesh_every,
        background_recipe=background_recipe,
        source_pose=source_pose,
        source_every=source_every,
        pixel_lift=pixel_lift,
        identity_every=identity_every,
    )
    write_json(OUT / "generator-training.json", training)
    recipe_path = OUT / "recipe.json"
    recipe = json.loads(recipe_path.read_text())
    recipe["generator"].update(
        {
            key: training[key]
            for key in (
                "parameters",
                "checkpoint_bytes",
                "pose_film",
                "geometric",
                "composite",
                "source_pose",
                "pixel_lift",
            )
        }
    )
    write_json(recipe_path, recipe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "prepare-mesh", "fit"))
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--parent-codes", action="store_true", help="Also prepare optional legacy parent latents")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--detail", type=float, default=0.0)
    parser.add_argument("--rate", type=float, default=0.0006)
    parser.add_argument("--pose-film", action="store_true")
    parser.add_argument("--overlap", type=float, default=0.0)
    parser.add_argument("--geometric", action="store_true")
    parser.add_argument("--online-every", type=int, default=0)
    parser.add_argument("--composite", action="store_true")
    parser.add_argument("--mesh-every", type=int, default=0)
    parser.add_argument(
        "--background-recipe", choices=("dark", "matched", "diverse"), default="dark"
    )
    parser.add_argument("--source-pose", action="store_true")
    parser.add_argument("--source-every", type=int, default=0)
    parser.add_argument("--pixel-lift", action="store_true")
    parser.add_argument("--identity-every", type=int, default=0)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    if args.action == "prepare":
        prepare(include_codes=args.parent_codes)
    elif args.action == "prepare-mesh":
        prepare_mesh_views()
    else:
        fit(
            args.steps,
            args.resume,
            args.detail,
            args.rate,
            args.pose_film,
            args.overlap,
            args.geometric,
            args.online_every,
            args.composite,
            args.mesh_every,
            args.background_recipe,
            args.source_pose,
            args.source_every,
            args.pixel_lift,
            args.identity_every,
        )


if __name__ == "__main__":
    main()
