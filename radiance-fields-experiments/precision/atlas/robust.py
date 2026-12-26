"""Train against pose errors produced by the same image-only registration used by the viewer."""

import numpy as np
import torch
from . import WORK, SEED
from .pose import load_pose
from .framing import load_framing, normalize, shifted
from .native import read, dense
from .register import register
from .scenes import BG


class Collections:
    def __init__(self, device="cuda"):
        self.device = device
        self.net = load_pose(device, WORK / "matching.pt")
        self.frames = load_framing(device)

    @torch.no_grad()
    def sample(self, key, index):
        rng = np.random.default_rng(SEED + index + 572000)
        idx, values, views, cams = read(key)
        standard = abs(cams[0, 0] - 139) < 0.001
        if standard:
            n = int(rng.choice([1, 3, 4], p=[0.4, 0.45, 0.15]))
        else:
            n = int(rng.choice([2, 3, 4], p=[0.18, 0.24, 0.58]))
        ref = 4 if n == 4 or rng.random() < 0.5 else 3
        images = torch.as_tensor(views, device=self.device).float() / 255
        images[..., :3] = torch.where(images[..., 3:] > 0, images[..., :3], images.new_tensor(BG))
        rgb = images[:n, ..., :3]
        if n > 1 and rng.random() < 0.35:
            rgb = normalize(self.frames, shifted(rgb, index + 3000), "selective").clone()
        if rng.random() < 0.23:
            # Shared illumination variation, independent exposure and sensor noise.
            gains = rgb.new_tensor(rng.uniform(0.84, 1.16, size=(n, 1, 1, 1)))
            noise = rgb.new_tensor(rng.normal(0, 0.008, size=tuple(rgb.shape)).astype("f"))
            bg = rgb.new_tensor(BG)
            mask = (rgb - bg).abs().amax(-1, keepdim=True) > 0.015
            rgb = torch.where(mask, (rgb * gains + noise).clamp(0, 1), rgb)
        ids, poses = register(self.net, rgb)
        # Training supervision has a world frame. Remove only the global azimuth
        # ambiguity, using the same anchor as for scoring. Relative errors remain.
        yaw = poses[0][0] - cams[ids[0], 0].item()
        aligned = [((a - yaw) % 360, p) for a, p in poses]
        target = dense(idx, values, self.device)
        return rgb[ids], aligned, target, cams[ref].tolist(), images[ref]
