"""Encode or replay eight aligned latent estimates for one posed source set."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compact_cell_detail import (
    load_cell_model,
    sparse_cell_payload,
    restore_cell_payload,
    quantize_local_values,
    decode_local_values,
)
from precision.consensus import fuse
from compact_geometry import PARENT, write_html
from precision.harmonics import encode
from compact_latent import load_compact, offset_cameras
from compact_latent_infer import source_tensor, image_file
from compact_local_detail import geometry_models, pipeline
from precision.pose_ensemble import restore, transform, transform_cameras
from precision.projected import load_projected

TRANSFORMS = tuple((turn, mirror) for mirror in (False, True) for turn in range(4))


def fingerprint(cells, projected):
    return dict(
        parent=pipeline.training.digest(PARENT),
        cells=pipeline.training.digest(cells),
        projected=pipeline.training.digest(projected),
    )


def surface(field, latent, code, planes, cameras, net, decoder):
    current = net.decode_cells(field, latent, code)
    return decoder.decode(planes, cameras, code, field, current)


@torch.inference_mode()
def estimate(parent, mask, net, decoder, images, cameras, payload=None, bits=16):
    if bits not in (8, 16):
        raise ValueError("Local precision must be 8 or 16 bits")
    outputs = []
    for i, (turn, mirror) in enumerate(TRANSFORMS):
        rgb, poses = transform(images, cameras, turn, mirror)
        latent, base, code, current = encode(parent, mask, net, rgb, poses)
        if payload is not None or bits == 8:
            keys, values = sparse_cell_payload(code)
            if bits == 8:
                values, scale = quantize_local_values(values)
                active = np.any(values != 0, axis=1)
                keys, values = keys[active], values[active]
                code = restore_cell_payload(keys, decode_local_values(values, scale), images.device)
                current = net.decode_cells(base, latent, code)
                if payload is not None:
                    payload[f"s{i}"] = scale
        if payload is not None:
            payload[f"i{i}"] = keys
            payload[f"v{i}"] = values
            payload[f"g{i}"] = latent[0].half().cpu().numpy()
        planes = decoder.planes(rgb, poses, current)
        if payload is not None:
            payload[f"p{i}"] = planes[0].half().cpu().numpy()
        field = decoder.decode(planes, poses, code, base, current)
        outputs.append(restore(field, turn, mirror))
    return fuse(outputs, len(cameras), "anchor")


def checked(value, shape, device):
    if value.shape != shape or value.dtype != np.float16 or not np.isfinite(value).all():
        raise ValueError("Invalid FP16 feature layout")
    return torch.from_numpy(value).to(device).float()[None]


@torch.inference_mode()
def decode(archive, weights, parent, net, decoder, device):
    with np.load(archive, allow_pickle=False) as payload:
        info = json.loads(str(payload["metadata"].item()))
        if info["weights"] != weights or info["version"] != 1 or info["bits"] not in (8, 16):
            raise ValueError("Incompatible ensemble archive or model weights")
        cams = np.asarray(info["cameras"], dtype=float)
        if (
            cams.ndim != 2
            or cams.shape[1] != 2
            or len(cams) < 1
            or not np.isfinite(cams).all()
            or (abs(cams[:, 1]) > 90).any()
        ):
            raise ValueError("Invalid camera layout")
        outputs = []
        for i, (turn, mirror) in enumerate(TRANSFORMS):
            poses = transform_cameras(cams.tolist(), turn, mirror)
            latent = checked(payload[f"g{i}"], (parent.latent_size,), device)
            planes = checked(payload[f"p{i}"], (len(poses), 8, 64, 64), device)
            values = payload[f"v{i}"]
            if info["bits"] == 8:
                values = decode_local_values(values, payload[f"s{i}"])
            if (
                (info["bits"] == 16 and values.dtype != np.float16)
                or values.ndim != 2
                or values.shape[1] != net.channels
            ):
                raise ValueError("Invalid ensemble cell array")
            code = restore_cell_payload(payload[f"i{i}"], values, device)
            base = parent.reconstruct(latent, True, poses[0])
            field = surface(base, latent, code, planes, poses, net, decoder)
            outputs.append(restore(field, turn, mirror))
    return fuse(outputs, len(cams), "anchor"), info


@torch.inference_mode()
def main(args):
    weights = fingerprint(args.cells, args.projected)
    net = load_cell_model(args.cells, args.device)
    decoder = load_projected(args.projected, weights["cells"], args.device)
    args.output.mkdir(exist_ok=True, parents=True)
    archive = args.archive
    if args.image:
        cameras = args.camera or [pipeline.ISO]
        if (
            len(cameras) != len(args.image)
            or not np.isfinite(cameras).all()
            or any(abs(b) > 90 for a, b in cameras)
        ):
            raise ValueError("Provide one finite yaw and pitch per image")
        parent, _, mask, _ = geometry_models("stage19-mask-lift", args.device)
        images = torch.stack([source_tensor(p, args.device, 64) for p in args.image])[None]
        background = images.new_tensor(pipeline.BACKGROUND)
        images = torch.where(
            (pipeline.quantize(images) == pipeline.quantize(background)).all(-1, keepdim=True),
            background,
            images,
        )
        payload = {}
        expected = estimate(parent, mask, net, decoder, images, cameras, payload, args.bits)
        archive = args.output / "ensemble.npz"
        info = dict(version=1, weights=weights, bits=args.bits, cameras=cameras)
        np.savez_compressed(archive, metadata=json.dumps(info), **payload)
    else:
        parent = load_compact(PARENT, args.device)
    if fingerprint(args.cells, args.projected) != weights:
        raise RuntimeError("Model weights changed during initialization")
    field, info = decode(archive, weights, parent, net, decoder, args.device)
    if args.image and not torch.equal(expected.half(), field.half()):
        raise RuntimeError("Replay mismatch")
    np.savez_compressed(args.output / "field.npz", rgba=field[0].half().cpu().numpy())
    for i, camera in enumerate(offset_cameras(info["cameras"][0], 12, "rings")):
        rgb = pipeline.render_field(field, *camera, side=64, alpha_aware=True)
        image_file(rgb[0], args.output / f"view-{i:02}.webp")
    info.update(bytes=archive.stat().st_size, mode="encode" if args.image else "replay")
    write_html(args.output / "result.json", json.dumps(info, indent=2))
    print(info["mode"], info["bytes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, action="append")
    source.add_argument("--archive", type=Path)
    parser.add_argument("--camera", type=float, nargs=2, action="append")
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--projected", type=Path, required=True)
    parser.add_argument("--bits", type=int, choices=(8, 16), default=16)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    torch.set_num_threads(2)
    with torch.backends.cudnn.flags(
        enabled=torch.backends.cudnn.enabled,
        benchmark=False,
        deterministic=True,
        allow_tf32=torch.backends.cudnn.allow_tf32,
    ):
        main(parser.parse_args())
