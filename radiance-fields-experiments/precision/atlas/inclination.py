"""Single-image pitch estimation, with yaw fixed by the output coordinate convention."""

import torch
from .scenes import RIG


@torch.no_grad()
def predict_one(net, rgb):
    pitch, rig, _ = net(rgb[None])
    logits = pitch[0, 0]
    values = torch.arange(-50, 75, 5, device=rgb.device, dtype=torch.float32)
    estimate = float(logits.softmax(-1) @ values)
    if float(rig[0, 0].softmax(-1)[0]) > 0.55:
        return list(RIG[:1])
    return [(139.0, estimate)]


class OneView:
    def __init__(self):
        from . import WORK
        from .pose import load_pose

        self.net = load_pose(path=WORK / "adapt.pt")

    @torch.no_grad()
    def sample(self, key, index):
        import numpy as np
        from . import SEED
        from .native import read, dense
        from .scenes import BG

        idx, values, views, cams = read(key)
        rng = np.random.default_rng(SEED + 144500 + index)
        source = 0 if rng.random() < 0.65 else int(rng.integers(1, 5))
        target = (source + int(rng.integers(1, 5))) % 5
        image = torch.as_tensor(views, device="cuda").float() / 255
        image[..., :3] = torch.where(image[..., 3:] > 0, image[..., :3], image.new_tensor(BG))
        rgb = image[source : source + 1, ..., :3]
        pitch = predict_one(self.net, rgb)[0][1]
        # Rotate the training gauge to the target field. No elevation label
        # enters the reconstruction. Yaw is fixed to 139 degrees at inference.
        pose = [(float(cams[source, 0]), pitch)]
        return rgb, pose, dense(idx, values, "cuda"), cams[target].tolist(), image[target]


def camera_prior(net, rgb):
    camera = predict_one(net, rgb)
    if abs(camera[0][1] - RIG[0][1]) < 7:
        return list(RIG[:1])
    return camera


def single_prediction(model, coarse, raw, rgb, cams):
    from .surface import preserve

    if tuple(map(tuple, cams)) == RIG[:1]:
        return preserve(coarse, raw, True)
    improved = model(raw, rgb, cams)
    # Retain the color estimate and some silhouette support of the first pass.
    field = torch.cat(
        [torch.lerp(raw[..., :3], improved[..., :3], 0.35), torch.lerp(raw[..., 3:], improved[..., 3:], 0.8)],
        -1,
    )
    return preserve(coarse, field, False)
