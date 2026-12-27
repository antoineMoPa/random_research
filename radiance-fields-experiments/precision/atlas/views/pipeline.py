"""One-image branch shared between local inference and the matched comparison."""

import torch
from .common import load
from .volume import Scene, load_depth
from .joint import Joint, inputs
from .fusion import Fusion
from ..surface import preserve


def four(local, rgb, cams):
    from ..benchmark import controls

    _, coarse = controls(local.model, rgb, cams)
    fine = preserve(coarse, local.head(coarse, rgb, cams))
    for net in local.extras:
        fine = net(fine, rgb, cams)
    return fine


def combine(primary, other, weight):
    """Trust the single-view geometry, use synthetic views more for color."""
    a = primary[..., 3:]
    b = other[..., 3:]
    strength = (0.55 * b / (0.45 * a + 0.55 * b).clamp_min(0.001)).clamp_max(0.85)
    color = torch.lerp(primary[..., :3], other[..., :3], strength)
    return torch.cat([color, torch.lerp(a, b, weight)], -1)


class Pipeline:
    def __init__(self, device, variant="joint", mix=None):
        self.scene = load(Scene(), "surfaceplus", device, 18000)
        self.depth = load_depth(device)
        self.variant = variant
        self.net = load(Joint() if variant == "joint" else Fusion(), variant, device, 12000)
        self.mix = mix

    def predict(self, local, coarse, raw, rgb, camera, observe=None):
        z, v, targets, generated, pred = inputs(self.scene, self.depth, rgb, camera)

        def restore(net, codes, volume, colors):
            field = net(raw, rgb, camera, codes, targets, volume, colors)
            field = preserve(coarse, field, False)
            for layer in local.extras:
                field = layer(field, rgb, [camera])
            return field

        field = restore(self.net, z, v, generated if self.variant == "joint" else None)
        if observe is not None:
            observe("Learned fusion", field)
            if self.variant == "joint":
                observe("Without RGB", restore(self.net, z, v, None))
        if self.mix is not None or observe is not None:
            synthetic = four(local, torch.cat([rgb, generated]), [camera] + targets)
            if observe is not None:
                observe("Synthetic as real", synthetic)
                for w in (0.0, 0.25, 0.45):
                    observe(f"Blend {w:.0%}", combine(field, synthetic, w))
            if self.mix is not None:
                field = combine(field, synthetic, self.mix)
        return field, pred
