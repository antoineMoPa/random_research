"""Test non-adversarial sharpness constraints on the shared surface."""

import torch
import torch.nn.functional as F
from .common import train, quality, load, SEED
from .volume import Scene, data_batch, paired, load_depth
from .warp import texture


def contrast(image, side):
    """Tile contrast of foreground colors at several scales."""
    a = image[:, 3:]
    rgb = image[:, :3]

    def avg(x):
        return F.avg_pool2d(x, side, side // 2)

    weight = avg(a)
    mean = avg(a * rgb) / weight.clamp_min(0.01)
    variance = avg(a * rgb.square()) / weight.clamp_min(0.01) - mean.square()
    return (variance.clamp_min(0) + 1e-5).sqrt() * weight


def objective(depth):
    def loss(net, data, i):
        rgb, source, target, truth, teacher = data_batch(data, i + 60000)
        _, out, coarse, field = net(rgb, source, target, depth)
        err = quality(out, truth)
        low = quality(coarse, F.avg_pool2d(truth, 4))
        a = teacher[:, 3:]
        area = a.sum().clamp_min(10)
        color = ((teacher[:, :3] - field[:, :3]).abs() * a).sum() / (3 * area)
        density = F.binary_cross_entropy(field[:, 3:4], a, weight=1 + 1.5 * a, reduction="sum") / area
        denom = truth[:, 3:].mean().clamp_min(0.05)
        energy = (texture(out) - texture(truth)).abs().mean() / denom
        for side in (12, 48):
            energy = energy + 0.4 * (contrast(out, side) - contrast(truth, side)).abs().mean() / denom
        uncertainty = (out[:, 3:] * (1 - out[:, 3:])).mean() / denom
        value = (
            err @ err.new_tensor([4.0, 1.25, 1.0])
            + low @ low.new_tensor([1.0, 0.65, 0.2])
            + color * 2
            + density * 0.21
        )
        return value + 2.8 * energy + 0.3 * uncertainty, torch.cat([err, energy[None], uncertainty[None]])

    return loss


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.39)
    torch.manual_seed(SEED)
    net = load(Scene(), "surfaceplus", expected=18000).train().requires_grad_(True)
    train("surfacedetail", net, objective(load_depth()), 2, 2, 0.000085, read=paired)
