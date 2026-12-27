"""Local RGB-only inference and immutable model selection for the loopback viewer."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from compact_geometry import write_html
from compact_latent import offset_cameras
from precision.infer import estimate
from precision.scale_data import UNSEEN
from precision.scale_eval import picture
from radiance_cycle.core import render_field
from . import WORK
from .pose import load_pose, ordered
from .framing import load_framing, normalize, plain_background
from .register import register
from .refine import load_head
from .scenes import BG
from .surface import preserve

PIXELS = 256 * 256 * 3
CONFIG = WORK / "viewer.json"


def inputs(body):
    if not body or len(body) > 12 * PIXELS or len(body) % PIXELS:
        raise ValueError("Expected one to twelve RGB images at 256px")
    data = np.frombuffer(body, dtype=np.uint8).reshape(-1, 256, 256, 3)
    return torch.from_numpy(data.copy()).float() / 255


def gallery(folder):
    rows = []
    for name in UNSEEN:
        path = folder / f"{name}.npz"
        if not path.is_file():
            continue
        with np.load(path) as data:
            source = [picture(torch.from_numpy(v[None]).float()) for v in data["views"][:3]]
        rows.append(dict(name=name, group="256px", source=source))
    return rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decoder(head, device):
    if head in ("native.pt", "robust.pt"):
        from .hybrid import load_hybrid

        return load_hybrid(head, device)
    return load_head(WORK / head, device)


def refinements(weights, device):
    nets = []
    if "correction.pt" in weights:
        from .correction import load_correction

        nets.append(load_correction("correction.pt", device))
    if "sheets.pt" in weights:
        from .correction import load_correction, blend_prior

        sheets, step = load_correction("sheets.pt", device)

        def blended(field, rgb, cams):
            if len(cams) == 1:
                return field
            return blend_prior(field, sheets(field, rgb, cams), cams)

        nets.append((blended, step))
    if "appearance.pt" in weights or "contrast.pt" in weights:
        from .appearance import load_appearance

        nets.append(
            load_appearance(
                "contrast.pt" if "contrast.pt" in weights else "appearance.pt", device, "native.pt"
            )
        )
    if any(step != 6000 for net, step in nets):
        raise ValueError("Incomplete fine decoder")
    return [net for net, step in nets]


def dependencies(pose, head):
    return [pose, head] + (
        ["depth.pt", "texture.pt", "framing.pt"] if head in ("native.pt", "robust.pt") else []
    )


def select(
    head,
    folder,
    mode,
    pose="pose.pt",
    joint=False,
    appearance=False,
    correction=False,
    sheets=False,
    ensemble=False,
    one=False,
    contrast=False,
):
    if head not in ("texture.pt", "atlas128.pt", "native.pt", "robust.pt"):
        raise ValueError("Select a completed checkpoint")
    expected = 10000 if head == "atlas128.pt" else 6000
    if decoder(head, "cpu")[1] != expected:
        raise ValueError("Incomplete training")
    if (
        torch.load(WORK / pose, map_location="cpu", weights_only=True)["step"]
        != {"pose.pt": 4000, "matching.pt": 12000, "adapt.pt": 9000}[pose]
    ):
        raise ValueError("Incomplete camera training")
    files = {p: digest(WORK / p) for p in dependencies(pose, head)}
    if appearance and contrast:
        raise ValueError("Choose a single color model")
    if appearance or correction or sheets or contrast:
        if head != "native.pt":
            raise ValueError("Fine decoders require native geometry")
        for name, enabled in [
            ("appearance.pt", appearance),
            ("correction.pt", correction),
            ("sheets.pt", sheets),
            ("contrast.pt", contrast),
        ]:
            if enabled:
                files[name] = digest(WORK / name)
        refinements(files, "cpu")
    if ensemble:
        if (
            pose != "matching.pt"
            or torch.load(WORK / "adapt.pt", map_location="cpu", weights_only=True)["step"] != 9000
        ):
            raise ValueError("Ensemble requires both camera models")
        files["adapt.pt"] = digest(WORK / "adapt.pt")
    if one:
        from .correction import load_correction

        if not ensemble or load_correction("one.pt", "cpu")[1] != 6000:
            raise ValueError("The single-image model requires the adapted cameras and completed training")
        files["one.pt"] = digest(WORK / "one.pt")
    config = dict(
        weights=files,
        ensemble=ensemble,
        one=one,
        joint=joint,
        head=head,
        pose=pose,
        mode=mode,
        gallery=gallery(folder),
    )
    write_html(CONFIG, json.dumps(config))


class Local:
    def __init__(self, model, config):
        self.model = model
        pose = config.get("pose", "pose.pt")
        for name in set(dependencies(pose, config["head"])) | set(config["weights"]):
            path = WORK / name
            if path.parent != WORK or config["weights"][name] != digest(path):
                raise RuntimeError("Atlas viewer weight mismatch")
        self.pose = load_pose(model.device, WORK / pose)
        if config.get("ensemble"):
            from .pose import Ensemble

            self.pose = Ensemble(self.pose, load_pose(model.device, WORK / "adapt.pt"))
        self.one = None
        if config.get("one"):
            from .correction import load_correction

            self.one = load_correction("one.pt", model.device)[0]
        self.head, _ = decoder(config["head"], model.device)
        self.extras = refinements(config["weights"], model.device)
        self.views = None
        if "view_model" in config:
            from .views.pipeline import Pipeline
            from .views.select import signature

            spec = config["view_model"]
            if not self.one or signature(config, spec["variant"], spec["weight"]) != spec:
                raise RuntimeError("One-image model mismatch")
            self.views = Pipeline(model.device, spec["variant"], spec["weight"])
        self.mode = config["mode"]
        self.joint = config.get("joint", False)
        self.framing = load_framing(model.device) if "framing.pt" in config["weights"] else None

    @torch.inference_mode()
    def reconstruct(self, images, previews=None, source_ids=None):
        model = self.model
        rgb = images.to(model.device)
        bg = rgb.new_tensor(BG)
        rgb = torch.where(((rgb - bg).abs() < 0.5 / 255).all(-1, keepdim=True), bg, rgb)
        order = list(range(len(rgb)))
        cropped = False
        if self.framing is not None:
            order = ordered(rgb)
            rgb = rgb[order]
            before = plain_background(rgb)
            rgb = normalize(self.framing, rgb, "selective") if len(rgb) > 1 else plain_background(rgb)
            cropped = not torch.equal(before, rgb)
        if self.one and len(rgb) == 1:
            from .inclination import camera_prior, single_prediction

            ids, cams = [0], camera_prior(self.pose, rgb)
        elif self.joint:
            from .alignment import refine_collection

            ids, cams, rgb = refine_collection(self.pose, rgb, cropped)
        else:
            ids, cams = register(self.pose, rgb)
            rgb = rgb[ids]
        if source_ids is not None:
            source_ids.extend(order[i] for i in ids)
        small = F.avg_pool2d(rgb.movedim(-1, 1), 4).movedim(1, -1)[None]
        code = model.parent.encode_images(small, cams).half().float()
        stage = model.parent.reconstruct(code, True, cams[0])
        atlas = estimate(model.parent, model.mask, model.net, model.decoder, small, cams)
        raw = self.head(atlas, rgb, cams)
        if self.views is not None and len(ids) == 1:
            fine, pred = self.views.predict(self, atlas, raw, rgb, cams[0])
            if previews is not None:
                previews.append(pred[..., :3])
        else:
            if self.one and len(ids) == 1:
                fine = single_prediction(self.one, atlas, raw, rgb, cams)
            else:
                fine = preserve(atlas, raw, len(ids) == 1)
            for net in self.extras:
                fine = net(fine, rgb, cams)
        preferred = int((len(ids) == 1 and self.mode == "multi") or self.mode == "compare")
        return code, (fine, atlas, stage), cams, preferred

    @torch.inference_mode()
    def response(self, images, include_views=False):
        previews = [] if include_views else None
        code, fields, cams, preferred = self.reconstruct(images, previews)
        chunks = [
            np.array([preferred, len(cams)], dtype="<u4").tobytes(),
            code.cpu().numpy().astype("<f4").tobytes(),
        ]
        poses = offset_cameras(cams[0], 12, "rings")
        for field in fields:
            side = field.shape[1]
            views = [render_field(field, *cam, side=64, steps=side, alpha_aware=True) for cam in poses]
            atlas = torch.cat([torch.cat(views[i : i + 6], 2) for i in (0, 6)], 1)
            premul = torch.cat((field[..., :3] * field[..., 3:], field[..., 3:]), -1)
            chunks.append(premul.half().cpu().numpy().astype("<f2", copy=False).tobytes())
            chunks.append(atlas.cpu().numpy().astype("<f4", copy=False).tobytes())
        if previews:
            strip = torch.cat(previews[0].unbind(), dim=1)
            chunks.append((strip.clamp(0, 1) * 255).round().byte().cpu().numpy().tobytes())
        return b"".join(chunks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("head", choices=["texture.pt", "atlas128.pt", "native.pt", "robust.pt"])
    p.add_argument("--folder", type=Path, default=Path("/tmp/scaleup-256-128"))
    p.add_argument("--mode", choices=["all", "multi", "compare"], default="compare")
    p.add_argument("--pose", choices=["pose.pt", "matching.pt", "adapt.pt"], default="pose.pt")
    p.add_argument("--joint", action="store_true")
    p.add_argument("--appearance", action="store_true")
    p.add_argument("--correction", action="store_true")
    p.add_argument("--sheets", action="store_true")
    p.add_argument("--ensemble", action="store_true")
    p.add_argument("--one", action="store_true")
    p.add_argument("--contrast", action="store_true")
    args = p.parse_args()
    select(
        args.head,
        args.folder,
        args.mode,
        args.pose,
        args.joint,
        args.appearance,
        args.correction,
        args.sheets,
        args.ensemble,
        args.one,
        args.contrast,
    )
