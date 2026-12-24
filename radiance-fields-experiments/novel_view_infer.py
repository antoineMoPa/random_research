"""Use a trained coordinate-conditioned generator with the existing voxel pipeline."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from novel_view import OUT, BASELINE, ViewGenerator, load_parent, pipeline
from novel_view_fusion import CAMERA_SET, Fusion, EVAL_MODES, generate
from novel_view_spatial import SpatialFusion


class NovelViewPipeline(nn.Module):
    def __init__(self, parent, generator, adapter=None, mode="baseline", strength=1.0):
        super().__init__()
        self.parent = parent
        self.generator = generator
        self.adapter = adapter
        self.mode = mode
        self.strength = strength
        self.cameras = adapter.cameras if isinstance(adapter, SpatialFusion) else CAMERA_SET

    @property
    def image_encoder(self):
        return self.parent.image_encoder

    def encode(self, field):
        return self.parent.encode(field)

    def decode(self, code):
        return self.parent.decode(code)

    def candidate_latents(self, image, cameras=None, source_camera=None):
        cameras = self.cameras if cameras is None else cameras
        return generate(self.generator, image, cameras, source_camera=source_camera)

    def candidate_images(self, image, cameras=None):
        cameras = self.cameras if cameras is None else cameras
        latent = self.candidate_latents(image, cameras)
        return self.generator.render(latent.flatten(0, 1)).unflatten(
            0, (len(image), len(cameras))
        )

    def image_field(self, image, candidate_latents=None, candidate_images=None):
        base = self.parent.image_code(image)
        if self.adapter is None:
            return self.parent.decode_image(base, image)
        spatial = self.mode.startswith("spatial-")
        mode = self.mode.removeprefix("spatial-").removesuffix("-direct")
        candidates = None
        if candidate_latents is not None and candidate_latents.shape != (
            len(image),
            len(self.cameras),
            16,
            8,
            8,
        ):
            raise ValueError(
                "Stored latents must match the ordered fusion cameras and source batch"
            )
        if mode.startswith("rgb"):
            if candidate_images is not None:
                if candidate_images.shape != (len(image), len(self.cameras), 64, 64, 4):
                    raise ValueError(
                        "Stored RGBA images must match the ordered fusion cameras and source batch"
                    )
                candidates = candidate_images
            elif candidate_latents is not None:
                candidates = self.generator.render(
                    candidate_latents.flatten(0, 1)
                ).unflatten(0, (len(image), len(self.cameras)))
            else:
                candidates = self.candidate_images(image)
            candidates = pipeline.quantize(candidates).float() / 255
        elif mode != "control":
            candidates = (
                candidate_latents
                if candidate_latents is not None
                else self.candidate_latents(image)
            )
        if spatial:
            baseline = self.parent.decode_image(base, image)
            adjusted = self.adapter(baseline, candidates)
            if self.strength == 1:
                return adjusted
            return (
                torch.logit(baseline.clamp(1e-5, 1 - 1e-5))
                .lerp(torch.logit(adjusted.clamp(1e-5, 1 - 1e-5)), self.strength)
                .sigmoid()
            )
        return self.parent.decode_image(
            base.lerp(self.adapter(base, candidates), self.strength), image
        )

    def forward(self, image):
        return self.image_field(image)


def load_pipeline(folder=OUT, mode="baseline", device="cuda"):
    folder = Path(folder)
    parent, record = load_parent(device)
    path = folder / "generator.pt"
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    generator = ViewGenerator(
        checkpoint.get("pose_film", False),
        checkpoint.get("geometric", False),
        checkpoint.get("composite", False),
        checkpoint.get("source_pose", False),
            checkpoint.get("pixel_lift", False),
    )
    generator.load_state_dict(checkpoint["state"])
    adapter = None
    strength = 1.0
    if mode.endswith("-calibrated"):
        mode = mode.removesuffix("-calibrated")
        calibration = json.loads((folder / "fusion-strengths.json").read_text())
        if calibration["generator"] != pipeline.training.digest(path):
            raise ValueError("Fusion calibration belongs to a different generator")
        strength = calibration["selected"][mode]
    if mode != "baseline":
        spatial = mode.startswith("spatial-")
        name = mode.removeprefix("spatial-")
        saved = torch.load(
            folder / (f"{mode}.pt" if spatial else f"fusion-{mode}.pt"),
            weights_only=True,
            map_location="cpu",
        )
        adapter = SpatialFusion(name, saved.get("cameras", CAMERA_SET)) if spatial else Fusion(mode.removesuffix("-direct"))
        if saved["generator"] != pipeline.training.digest(path):
            raise ValueError(
                "Adapter was trained with a different generator checkpoint"
            )
        recipe = json.loads((folder / "recipe.json").read_text())
        if (
            saved.get("parent", recipe["parent_checkpoint_sha256"])
            != record["checkpoint_sha256"]
        ):
            raise ValueError("Adapter was trained against a different voxel parent")
        adapter.load_state_dict(saved["state"])
    model = (
        NovelViewPipeline(parent, generator, adapter, mode, strength)
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    model.generator_sha256 = pipeline.training.digest(path)
    return model


def load_accepted_pipeline(device="cuda"):
    folder = BASELINE / "novel-view"
    if not (folder / "provenance.json").is_file():
        return load_pipeline(OUT, "baseline", device)
    record = json.loads((folder / "provenance.json").read_text())
    if not record["quality_accepted"]:
        raise ValueError("The accepted novel-view manifest is invalid")
    return load_pipeline(folder, record["mode"], device)


def save_views(path, latent, cameras, generator_sha256, bits=16, source_sha256=None, source_camera=None):
    metadata = dict(
        cameras=np.array(cameras),
        bits=bits,
        generator_sha256=generator_sha256,
        source_sha256=source_sha256 or "",
        source_camera=np.asarray(pipeline.ISO if source_camera is None else source_camera),
    )
    if bits == 16:
        stored = latent.half()
        np.savez_compressed(path, latents=stored.cpu().numpy(), **metadata)
        return stored.float()
    from novel_view_quantize import encode_latent, decode_latent

    values, scale = encode_latent(latent, bits)
    np.savez_compressed(
        path, latents=values.cpu().numpy(), scale=scale.cpu().numpy(), **metadata
    )
    return decode_latent(values, scale, bits)


def load_views(path, cameras, generator_sha256, device, source_sha256=None, source_camera=None):
    with np.load(path, allow_pickle=False) as archive:
        if archive["generator_sha256"].item() != generator_sha256:
            raise ValueError(
                "Stored view latents were generated by a different checkpoint"
            )
        if source_sha256 and archive["source_sha256"].item() != source_sha256:
            raise ValueError("Stored view latents belong to a different source image")
        stored_source_camera = archive["source_camera"] if "source_camera" in archive else np.asarray(pipeline.ISO)
        expected_source_camera = np.asarray(pipeline.ISO if source_camera is None else source_camera)
        if stored_source_camera.shape != (2,) or not np.allclose(stored_source_camera, expected_source_camera):
            raise ValueError("Stored view latents belong to a different source camera")
        stored_cameras = archive["cameras"]
        if stored_cameras.shape != np.asarray(cameras).shape or not np.allclose(
            stored_cameras, cameras
        ):
            raise ValueError(
                "Stored view latents do not match the requested ordered cameras"
            )
        bits = int(archive["bits"].item())
        values = torch.from_numpy(archive["latents"]).to(device)
        if bits == 16:
            latent = values.float()
        elif bits in (4, 8):
            from novel_view_quantize import decode_latent

            scale = torch.from_numpy(archive["scale"]).to(device)
            latent = decode_latent(values, scale, bits)
        else:
            raise ValueError("Unsupported latent bit depth")
    if latent.shape != (len(cameras), 16, 8, 8) or not torch.isfinite(latent).all():
        raise ValueError("Invalid stored candidate-view latent shape or values")
    return latent[None]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    modes = (
        *EVAL_MODES,
        "spatial-control",
        "spatial-rgb",
        "spatial-latent",
        "spatial-rgb-delta",
        "spatial-latent-attention",
    )
    parser.add_argument(
        "--mode",
        choices=("accepted", "baseline", *modes, *(m + "-calibrated" for m in modes)),
        default="accepted",
    )
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--camera", action="append", nargs=2, type=float, metavar=("YAW", "PITCH")
    )
    parser.add_argument(
        "--source-camera", nargs=2, type=float, metavar=("YAW", "PITCH")
    )
    parser.add_argument(
        "--latents-only",
        action="store_true",
        help="Save compressed per-camera latent values instead of image files",
    )
    parser.add_argument("--latent-bits", type=int, choices=(4, 8, 16), default=16)
    parser.add_argument(
        "--candidate-cache",
        type=Path,
        help="Reuse a stored ordered-camera latent archive for voxel reconstruction",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = (
        load_accepted_pipeline(args.device)
        if args.mode == "accepted"
        else load_pipeline(args.folder, args.mode, args.device)
    )
    image = (
        Image.open(args.image).convert("RGB").resize((64, 64), Image.Resampling.LANCZOS)
    )
    pixels = np.array(image)
    source_sha256 = hashlib.sha256(pixels.tobytes()).hexdigest()
    source = torch.from_numpy(pixels[::-1].copy()).to(args.device)[None].float() / 255
    cameras = args.camera or model.cameras
    args.output.mkdir(parents=True, exist_ok=True)
    if args.source_camera and not model.generator.source_pose:
        parser.error("This generator was trained for the canonical source camera")
    cached = (
        load_views(
            args.candidate_cache,
            model.cameras,
            model.generator_sha256,
            args.device,
            source_sha256,
            args.source_camera,
        )
        if args.candidate_cache
        else None
    )
    matches_fusion = (
        tuple(tuple(camera) for camera in cameras) == model.cameras
    )
    latents = (
        cached
        if cached is not None and matches_fusion
        else model.candidate_latents(source, cameras, args.source_camera)
    )
    if args.latents_only:
        latents = save_views(
            args.output / "views.npz",
            latents[0],
            cameras,
            model.generator_sha256,
            args.latent_bits,
            source_sha256,
            args.source_camera,
        )[None]
    else:
        images = model.generator.render(latents[0])
        for i, view in enumerate(images):
            rgba = pipeline.quantize(view.flip(0)).cpu().numpy()
            Image.fromarray(rgba).save(
                args.output / f"view-{i:02}.webp", lossless=True, exact=True
            )
    canonical = source
    if args.source_camera:
        canonical = model.generator.render(
            model.candidate_latents(source, [pipeline.ISO], args.source_camera)[0]
        )[..., :3]
    fusion_latents = (
        cached if cached is not None else (latents if matches_fusion else None)
    )
    if fusion_latents is None and args.source_camera and model.adapter is not None:
        fusion_latents = model.candidate_latents(source, model.cameras, args.source_camera)
    field = model.image_field(canonical, candidate_latents=fusion_latents)
    np.savez_compressed(args.output / "field.npz", rgba=field[0].half().cpu().numpy())
    print("Saved", args.output)


if __name__ == "__main__":
    main()
