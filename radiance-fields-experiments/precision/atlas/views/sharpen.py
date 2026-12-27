"""Sharpen the predicted surface renders while maintaining mesh supervision."""

import torch
import torch.nn.functional as F
from .adversarial import Objective
from .common import train, quality, load, SEED
from .volume import Scene, data_batch, paired, load_depth


class Joint(Objective):
    def __call__(self, net, data, i):
        rgb, source, target, truth, teacher = data_batch(data, i + 30000)
        _, out, coarse, field = net(rgb, source, target, self.depth)
        value, terms = self.score(out, truth, i)
        low = quality(coarse, F.avg_pool2d(truth, 4))
        a = teacher[:, 3:]
        area = a.sum().clamp_min(10)
        color = ((teacher[:, :3] - field[:, :3]).abs() * a).sum() / (3 * area)
        density = F.binary_cross_entropy(field[:, 3:4], a, weight=1 + 1.5 * a, reduction="sum") / area
        return value + low @ low.new_tensor([1.0, 0.65, 0.2]) + color * 2 + density * 0.21, terms


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.39)
    torch.manual_seed(SEED)
    net = load(Scene(), "surfaceplus", expected=18000).train().requires_grad_(True)
    train("surfacesharp", net, Joint(None, load_depth()), 3, 2, 0.000108, read=paired)
