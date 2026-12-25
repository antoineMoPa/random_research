"""Render one or more posed photos with an experimental native-resolution head."""

import argparse
import math
from pathlib import Path
import numpy as np
import torch
from compact_latent_infer import source_tensor, image_file
from compact_geometry import depth_target
from precision.infer import estimate, offset_cameras
from precision.scaleup import Model, frozen, resize_field
from precision.scale_eval import load
from radiance_cycle.core import render_field


@torch.inference_mode()
def run(args):
    model = Model(args.device)
    head, info = load(args.name, args.side, 256, args.device)
    cams = args.camera
    rgb = torch.stack([source_tensor(p, args.device, 256) for p in args.image])
    if args.ensemble:
        low = torch.nn.functional.avg_pool2d(rgb.movedim(-1, 1), 4).movedim(1, -1)[None]
        base = estimate(model.parent, model.mask, model.net, model.decoder, low, cams)
        depths = torch.stack([depth_target(base, c)[0] for c in cams]).movedim(-1, 1)
    else:
        base, depths = frozen(model, rgb, cams)
    field = head(resize_field(base, args.side), head.planes(rgb, 256), depths, cams, info["tile"])
    args.output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output / "field.npz", rgba=field[0].half().cpu().numpy())
    for i, pose in enumerate(offset_cameras(cams[0], 12, "rings")):
        render = render_field(field, *pose, side=256, steps=128, alpha_aware=True)
        image_file(render[0], args.output / f"view-{i:02}.webp")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="retention")
    p.add_argument("--side", type=int, choices=(64, 128), default=128)
    p.add_argument("--image", type=Path, action="append", required=True)
    p.add_argument("--camera", type=float, nargs=2, action="append", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--ensemble", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if (
        len(args.image) != len(args.camera)
        or len(args.image) > 12
        or any(not math.isfinite(y) or not -90 <= a <= 90 for y, a in args.camera)
    ):
        p.error("Provide a yaw and pitch per input for up to twelve images.")
    run(args)
