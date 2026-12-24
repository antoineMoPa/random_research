"""Coordinate-aware multiview residual fusion trained against real voxel targets."""

import argparse
import math
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from novel_view import OUT, CACHE, SEED, arrays, load_parent, pipeline, TargetRows, pose
from novel_view_fusion import CAMERA_SET, load_generator, generate
from daytime_image_teacher import tversky_loss, symmetry_loss, models


class SpatialFusion(nn.Module):
    def __init__(self, mode, cameras=CAMERA_SET):
        super().__init__()
        self.mode = mode
        self.cameras = tuple(tuple(camera) for camera in cameras)
        if not self.cameras:
            raise ValueError("Spatial fusion requires at least one camera")
        side = 32
        axis = torch.linspace(-1, 1, side)
        xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1)
        grids = []
        for yaw, pitch in self.cameras:
            a, p = math.radians(yaw), math.radians(pitch)
            right = xyz.new_tensor([math.cos(a), 0, -math.sin(a)])
            up = xyz.new_tensor(
                [-math.sin(a) * math.sin(p), math.cos(p), -math.cos(a) * math.sin(p)]
            )
            grids.append(
                torch.stack((xyz @ right, xyz @ up), -1).reshape(-1, 1, 2) / 1.08
            )
        self.register_buffer("grids", torch.stack(grids), persistent=False)
        self.register_buffer("positions", xyz.movedim(-1, 0)[None], persistent=False)
        self.side = side
        if mode in ("latent", "latent-attention"):
            self.compress = nn.Conv2d(16, 8 if mode == "latent-attention" else 4, 1)
        if mode == "latent-attention":
            self.register_buffer("camera_coordinates", pose(self.cameras, "cpu"), persistent=False)
            self.view_attention = nn.Sequential(nn.Conv3d(23, 16, 1), nn.SiLU(), nn.Conv3d(16, 1, 1))
        count = (
            0
            if mode == "control"
            else (16 if mode == "latent-attention" else len(self.cameras) * (8 if mode == "rgb-delta" else 4))
        )
        self.network = nn.Sequential(
            nn.Conv3d(count + 7, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv3d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv3d(32, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv3d(16, 4, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, field, candidates=None):
        batch = len(field)
        original = field.movedim(-1, 1)
        features = [
            F.avg_pool3d(original, 2),
            self.positions.expand(batch, -1, -1, -1, -1),
        ]
        if self.mode != "control":
            if self.mode == "rgb-delta":
                reference = []
                with torch.no_grad(), torch.autocast("cuda", enabled=False):
                    for camera in self.cameras:
                        rgb, alpha = pipeline.render_field(
                            field.float(), *camera, side=64, steps=48, return_alpha=True
                        )
                        reference.append(torch.cat((rgb, alpha[..., None]), -1))
                candidates = torch.cat(
                    (candidates, candidates - torch.stack(reference, 1)), -1
                )
            values = candidates.flatten(0, 1)
            if self.mode.startswith("rgb"):
                values = values.movedim(-1, 1)
            else:
                values = self.compress(values)
            lifted = F.grid_sample(
                values.float(), self.grids.repeat(batch, 1, 1, 1), align_corners=False
            )
            if self.mode == "latent-attention":
                views = len(self.cameras)
                lifted = lifted.reshape(batch, views, 8, self.side, self.side, self.side)
                context = torch.cat(features, 1)[:, None].expand(-1, views, -1, -1, -1, -1)
                coordinates = self.camera_coordinates[None, :, :, None, None, None].expand(batch, -1, -1, self.side, self.side, self.side)
                logits = self.view_attention(torch.cat((lifted, context, coordinates), 2).flatten(0, 1)).unflatten(0, (batch, views))
                weights = logits.float().softmax(1)
                features.extend(((weights*lifted).sum(1), lifted.amax(1)))
            else:
                features.append(lifted.reshape(batch, -1, self.side, self.side, self.side))
        residual = self.network(torch.cat(features, 1)).float()
        residual = F.interpolate(
            residual, size=original.shape[2:], mode="trilinear", align_corners=True
        )
        return (
            (torch.logit(original.float().clamp(1e-5, 1 - 1e-5)) + residual)
            .sigmoid()
            .movedim(1, -1)
        )


def loss(prediction, target, orbit=False, orbit_weight=0.15, orbit_cameras=CAMERA_SET,
         visible_color_weight=0.0, visible_detail_weight=0.0):
    alpha = target[..., 3]
    opacity = prediction[..., 3]
    residual = prediction[..., :3] - target[..., :3]
    rgb = models.color.weighted_error(residual, alpha)
    detail = models.color.color_detail(residual, alpha)
    bce = F.binary_cross_entropy(
        opacity.clamp(1e-5, 1 - 1e-5), alpha, weight=1 + 3 * alpha
    )
    objective = (
        0.5 * bce
        + 0.5 * tversky_loss(opacity, alpha, 0.5)
        + 0.25 * rgb
        + 0.25 * detail
        + 0.35 * symmetry_loss(opacity, alpha)
    )
    if orbit:
        yaw, pitch = orbit_cameras[int(torch.randint(len(orbit_cameras), ()))]
        projected, silhouette = pipeline.render_field(
            prediction, yaw, pitch, side=32, steps=32, return_alpha=True
        )
        with torch.no_grad():
            reference, occupied = pipeline.render_field(
                target, yaw, pitch, side=32, steps=32, return_alpha=True
            )
        overlap = 1 - 2 * (silhouette * occupied).sum((1, 2)) / (
            silhouette + occupied
        ).sum((1, 2)).clamp_min(1e-6)
        mask = F.binary_cross_entropy(
            silhouette.clamp(1e-6, 1 - 1e-6), occupied, weight=1 + 3 * occupied
        )
        color = ((projected - reference).abs() * (1 + 3 * occupied[..., None])).mean()
        objective = objective + orbit_weight * (overlap.mean() + 0.25 * mask + 0.15 * color)
        if visible_color_weight or visible_detail_weight:
            # Weight visible chromatic surfaces directly, using the target mask so
            # opacity changes cannot hide their color error.
            chroma = reference.amax(-1) - reference.amin(-1)
            visible = occupied * (1 + 2 * chroma)
            residual = projected - reference
            objective = objective + visible_color_weight * models.color.weighted_error(residual, visible)
            objective = objective + visible_detail_weight * models.color.color_detail(residual, occupied)

    return objective


def fit(mode, steps, rate, resume=None, orbit_weight=.15, full_orbit=False, diverse_backgrounds=False):
    src, _, codes, ready = arrays()
    ids = np.flatnonzero(ready)
    rows = TargetRows()
    parent, record = load_parent()
    assert rows.digest == record["dataset_sha256"]
    generator = load_generator()
    cameras = CAMERA_SET
    saved = None
    if resume is not None:
        saved = torch.load(resume, weights_only=True, map_location="cpu")
        if (
            saved["mode"] != mode
            or saved.get("parent", record["checkpoint_sha256"])
            != record["checkpoint_sha256"]
        ):
            raise ValueError(
                "Spatial continuation requires compatible mode and parent decoder"
            )
        cameras = tuple(tuple(camera) for camera in saved.get("cameras", CAMERA_SET))
    model = SpatialFusion(mode, cameras).cuda()
    if saved is not None:
        model.load_state_dict(saved["state"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=rate * 0.1
    )
    rng = np.random.default_rng(SEED)
    noise_rng = torch.Generator(device='cuda').manual_seed(SEED+17)
    from rolling_orbit import CAMERAS as all_orbit_cameras
    orbit_cameras = all_orbit_cameras if full_orbit else CAMERA_SET
    started = time.time()
    history = []
    for step in range(1, steps + 1):
        batch = rng.choice(ids, 4)
        pixels = torch.from_numpy(src[batch]).cuda()
        target = torch.stack([rows.row(int(i)) for i in batch])
        bg = target.new_tensor(pipeline.BACKGROUND)
        matte = (pixels == pipeline.quantize(bg)).all(-1, keepdim=True)
        source = torch.where(matte, bg, pixels.float() / 255)
        if diverse_backgrounds:
            source = pipeline.noisy_background(source, bg, pipeline.quantize(bg), .5, .1, noise_rng, diverse=True)
        elif step % 2:
            if step % 4 == 1:
                texture = (bg + 0.1 * torch.randn_like(source)).clamp(0, 1)
            else:
                colors = torch.rand((len(batch), 2, 3), device="cuda") * 0.75 + 0.1
                stripe = (torch.arange(64, device="cuda") // 8 % 2).long()
                texture = colors[:, stripe, None, :].expand_as(source)
            source = torch.where(matte, texture, source)
        # Recompute source encodings, preserving the parent's source feedback.
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            baseline = parent.image_field(source)
            candidates = (
                None
                if mode == "control"
                else generate(generator, source, cameras, rgb=mode.startswith("rgb"))
            )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(baseline, candidates)
        objective = loss(prediction, target, orbit=True, orbit_weight=orbit_weight, orbit_cameras=orbit_cameras)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        schedule.step()
        if step % 100 == 0 or step == steps:
            history.append(
                dict(
                    step=step,
                    loss=float(objective),
                    baseline=float(loss(baseline, target)),
                    seconds=time.time() - started,
                )
            )
            print(mode, history[-1], flush=True)
        if step % 500 == 0 or step == steps:
            path = OUT / f"spatial-{mode}.pt"
            pending = path.with_suffix(".pending")
            torch.save(
                dict(
                    state=model.state_dict(),
                    mode=mode,
                    steps=step,
                    generator=pipeline.training.digest(OUT / "generator.pt"),
                    parent=record["checkpoint_sha256"],
                    cameras=cameras,
                    orbit_weight=orbit_weight,
                    full_orbit=full_orbit,
                    diverse_backgrounds=diverse_backgrounds,
                    history=history,
                    resume=str(resume) if resume else None,
                ),
                pending,
            )
            pending.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("control", "rgb", "latent", "rgb-delta", "latent-attention"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--rate", type=float, default=0.0005)
    parser.add_argument("--resume", type=str)
    parser.add_argument("--orbit-weight", type=float, default=.15)
    parser.add_argument("--full-orbit", action="store_true")
    parser.add_argument("--diverse-backgrounds", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    fit(args.mode, args.steps, args.rate, args.resume, args.orbit_weight, args.full_orbit, args.diverse_backgrounds)
