"""Matched one-image evaluation. Neither the generator nor the field receives reference poses."""

import argparse
import json
import time
import torch
from compact_geometry import write_html
from compact_local_detail import image_detail
from precision.scale_eval import picture
from precision.viewer import Model
from radiance_cycle.core import render_field
from ..local import Local, CONFIG
from ..benchmark import native_metrics, thin_mask
from ..surface import preserve
from ..report import publish
from . import ROOT
from .panel import cases, angles, HELD
from .common import load
from .pipeline import four, Pipeline


def baseline():
    config = json.loads(CONFIG.read_text())
    config.pop("view_model", None)
    return Local(Model("cuda"), config)


def renders(field, targets):
    output = []
    for cam in targets:
        image, mask = render_field(field, *cam, side=256, steps=128, alpha_aware=True, return_alpha=True)
        output.append(torch.cat([image, mask[..., None]], -1))
    return torch.cat(output)


def compare(images, truth):
    scores = []
    for im, ref in zip(images, truth, strict=True):
        _, rgb, _, detail = image_detail(
            im[None, ..., :3], im[None, ..., 3], ref[None, ..., :3], ref[None, ..., 3]
        )
        a, b = im[..., 3] >= 0.5, ref[..., 3] >= 0.5
        scores.append(torch.stack([rgb, detail, (a & b).sum() / (a | b).sum().clamp_min(1)]))
    return dict(zip(["rgb", "detail", "silhouette"], torch.stack(scores).mean(0).tolist()))


class Generate:
    def __init__(self, name, temperature=0.65):
        from .generator import Generator
        from ..depth import load_depth
        from .codec import codec

        if name.startswith("diffusion"):
            from .denoise import Denoiser, Condition

            self.sampler = load(Denoiser(), name)
            self.condition = Condition()
            self.temperature = temperature
            return
        self.depth = load_depth()
        if name.startswith(("surface", "points")):
            from .volume import Scene

            self.scene = load(Scene(), name)
            return
        if name.startswith("warp"):
            from .warp import Transfer, prior_model

            self.prior = prior_model()
            self.transfer = load(Transfer(), name)
            return
        self.net = load(Generator(name.startswith("latent")), name)
        self.auto = codec() if self.net.latent else None

    def __call__(self, rgb, camera, targets):
        src = rgb.new_tensor([camera])
        dst = rgb.new_tensor([targets])
        if hasattr(self, "sampler"):
            from .denoise import sample

            z, images, volume = sample(
                self.sampler, self.condition, rgb.movedim(-1, 1), src, dst, temperature=self.temperature
            )
            return z, images.movedim(1, -1), volume
        if hasattr(self, "scene"):
            z, images, _, volume = self.scene(rgb.movedim(-1, 1), src, dst, self.depth)
            return z, images.movedim(1, -1), volume
        if hasattr(self, "transfer"):
            z, images, _, volume = self.transfer(self.prior, self.depth, rgb.movedim(-1, 1), src, dst)
            return z, images.movedim(1, -1), volume
        z, images, mask, volume = self.net(rgb.movedim(-1, 1), src, dst, self.depth)
        if images is None:
            images = self.auto.decode(z)
        return z, images.movedim(1, -1), volume


@torch.inference_mode()
def check(args):
    torch.cuda.set_per_process_memory_fraction(0.41)
    local = baseline()
    gen = Generate(args.generator, args.temperature) if args.generator else None
    if args.adapter:
        from .adapter import Adapter
        from .fusion import Fusion

        fused = args.adapter.startswith("fusion")
        adapter = load(Fusion() if fused else Adapter(), args.adapter)
    pipe = Pipeline("cuda", args.pipeline, args.weight) if args.pipeline else None
    if pipe:
        from .select import signature

        spec = signature(json.loads(CONFIG.read_text()), args.pipeline, args.weight)
    if args.replication:
        locked = json.loads((ROOT / "heldout.json").read_text())
        if not args.test or not pipe or spec != locked["signature"]:
            raise ValueError("Replication must use the original test configuration")
    rows = []
    start = time.monotonic()
    for i, (meta, images, cams, truth) in enumerate(cases(args.test, extra=args.replication)):
        rgb = images[:1, ..., :3]
        _, (original, atlas, stage), poses, _ = local.reconstruct(rgb)
        camera = poses[0]
        requested = angles(camera)
        unseen = angles(camera, HELD)
        row = dict(
            name=meta["name"],
            id=meta["id"],
            source=meta["trellis"]["file_identifier"],
            author=meta["objaverse"]["author"],
            angle=camera[1],
            pitch_error=abs(camera[1] - cams[0][1]),
            views={},
            fields={},
        )
        show = i < (8 if args.test else 4)
        if show:
            row["samples"] = {
                "Input": picture(rgb),
                "Mesh": [picture(x[None]) for x in images[1:4]],
                "Other angle": picture(images[4:5]),
            }
        thin = thin_mask(truth[..., None].expand(-1, -1, -1, -1, 4))

        def view(name, result):
            row["views"][name] = compare(result, images[1:4])
            if args.test:
                row.setdefault("angles", {})[name] = [
                    compare(result[j : j + 1], images[j + 1 : j + 2]) for j in range(3)
                ]
            if show:
                row["samples"][name] = [picture(x[None]) for x in result]

        def field(name, volume):
            stats = native_metrics(volume, truth.bool(), thin, camera[0] - cams[0][0])
            result = renders(volume, unseen)
            stats.update(compare(result, images[4:]))
            row["fields"][name] = stats
            if show:
                row["samples"][name + " 3D"] = picture(result[:1])

        for name, volume in (("Stage 19", stage), ("Atlas-64", atlas), ("Atlas-128", original)):
            view(name, renders(volume, requested))
            field(name, volume)
        if args.oracle:
            field("Four real images", four(local, images[:4, ..., :3], [camera] + requested))
        if args.codec:
            from .codec import codec

            if i == 0:
                auto = codec()
            real = images[1:4, ..., :3].movedim(-1, 1)
            view("Codec ceiling", auto.decode(auto.encode(real)).movedim(1, -1))
        if pipe:
            raw = local.head(atlas, rgb, poses)
            candidate, pred = pipe.predict(local, atlas, raw, rgb, camera, None if args.test else field)
            view("Three predicted views", pred)
            if args.test:
                field("Atlas-128 + views", candidate)
                view("Rendered reconstruction", renders(candidate, requested))
        if gen:
            z, pred, vol = gen(rgb, camera, requested)
            view(args.label, pred)
            if z is not None:
                row["code_shape"] = list(z.shape)
            if args.adapter:
                raw = local.head(atlas, rgb, poses)
                variants = [("No view codes", 0, None), ("Two codes", 2, None), ("Three codes", 3, None)]
                if fused:
                    from .fusion import features

                    z, vol, _ = features(gen.scene, gen.depth, rgb, camera)
                    variants.extend([("Volume only", 0, vol), ("Codes + volume", 3, vol)])
                for label, num, volume in variants:
                    proposed = adapter(raw, rgb, camera, z[:num] if num else None, requested[:num], volume)
                    field(label + " raw", proposed)
                    output = preserve(atlas, proposed, False)
                    for layer in local.extras:
                        output = layer(output, rgb, poses)
                    field(label, output)
            prepared = pred[..., :3]
            prepared = torch.where(
                pred[..., 3:] > args.cut, prepared, prepared.new_tensor([0.068, 0.073, 0.101])
            )
            if not args.adapter:
                candidate = four(local, torch.cat([rgb, prepared]), [camera] + requested)
                field(args.label, candidate)
            if args.mix and not args.adapter:
                field("Blended", torch.lerp(original, candidate, args.mix))
        rows.append(row)
        print(
            i + 1,
            round(time.monotonic() - start, 2),
            [round(v["native_iou"], 3) for v in row["fields"].values()],
            flush=True,
        )
    data = dict(
        name=args.name,
        pipeline=args.pipeline,
        weight=args.weight,
        description=args.description,
        rows=rows,
        test=args.test,
    )
    if pipe:
        data["signature"] = spec
    text = json.dumps(data, allow_nan=False)
    write_html(ROOT / (args.name + ".json"), text)
    if not args.replication:
        write_html(ROOT / "latest.json", text)
    publish("One-image comparison complete · " + args.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--description", default="Matched single-image controls and an extra-input reference.")
    p.add_argument("--generator")
    p.add_argument("--pipeline", choices=["fusion", "joint"])
    p.add_argument("--weight", type=float)
    p.add_argument("--adapter")
    p.add_argument("--temperature", type=float, default=0.65)
    p.add_argument("--label", default="Generated RGB")
    p.add_argument("--mix", type=float, default=0.0)
    p.add_argument("--cut", type=float, default=0.45)
    p.add_argument("--test", action="store_true")
    p.add_argument("--codec", action="store_true")
    p.add_argument("--replication", action="store_true")
    p.add_argument("--oracle", action="store_true")
    check(p.parse_args())
