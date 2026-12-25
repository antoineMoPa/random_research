"""Independent, deterministic thin-object stress set for final evaluation only."""

import math
import numpy as np
import torch

from compact_local_detail import pipeline


def objects(device="cuda"):
    axis = torch.arange(64, device=device) - 31.5
    xx, yy, zz = torch.meshgrid(axis, axis, axis, indexing="ij")
    for family in ("glider", "desk", "screen"):
        for seed in range(8):
            rng = np.random.default_rng(940013 + seed + 100 * ("glider", "desk", "screen").index(family))
            yaw = rng.uniform(-0.9, 0.9)
            x = xx * math.cos(yaw) + zz * math.sin(yaw)
            z = zz * math.cos(yaw) - xx * math.sin(yaw)
            y = yy + 0.5
            width = int(rng.integers(16, 25))
            depth = int(rng.integers(11, 19))
            field = torch.zeros((1, 64, 64, 64, 4), device=device)
            palette = torch.as_tensor(rng.uniform(0.08, 0.93, (4, 3)), device=device, dtype=field.dtype)
            pitch = int(rng.integers(3, 7))

            def paint(mask, color):
                field[0, ..., 3].masked_fill_(mask, 1)
                field[0, ..., :3] = torch.where(mask[..., None], color, field[0, ..., :3])

            if family == "glider":
                paint((x.square() + y.square() < 13) & (z.abs() < depth + 5), palette[2])
                panel = (
                    (x.abs() < width)
                    & ((z + 0.32 * x.abs()).abs() < 7 - 0.16 * x.abs())
                    & (y.abs() <= seed % 2)
                )
                paint((x.abs() < 10) & ((z + depth).abs() < 3) & (y == 1), palette[3])
                paint((x.abs() < 1) & ((z + depth).abs() < 3) & (y > 0) & (y < 9), palette[2])
            elif family == "desk":
                paint(
                    ((x.abs() - width + 3).abs() <= 1.5)
                    & ((z.abs() - depth + 3).abs() <= 1.5)
                    & (y < 9)
                    & (y > -14),
                    palette[2],
                )
                panel = (x.abs() <= width) & (z.abs() <= depth) & (y >= 9) & (y <= 9 + seed % 2)
            else:
                paint((x.abs() < 2) & (z.abs() < 2) & (y >= -18) & (y < 6), palette[2])
                paint((x.abs() < 10) & (z.abs() < 7) & (y == -18), palette[3])
                panel = (x.abs() < width) & ((y - 6).abs() < depth) & (z.abs() <= 0.65 + seed % 2 * 0.5)
            stripe = (x / pitch).floor()
            if seed % 2:
                stripe = stripe + ((y if family == "screen" else z) / pitch).floor()
            paint(panel, palette[stripe.long().remainder(2)])
            yield family, f"{family}-{seed}", field, panel[None]


def cases(device="cuda"):
    for group, name, target, panel in objects(device):
        for count in (1, 3):
            cams = ((121, 28),) if count == 1 else ((121, 28), (7, -8), (76, 5))
            images = torch.stack(
                [pipeline.render_field(target, *cam, side=64, alpha_aware=True) for cam in cams], 1
            )
            yield group, name, target, images, cams, panel
