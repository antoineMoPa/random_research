"""Compare projected image codes with the generator's underlying volume.

Keep all extra branches behind zero-initialized projections. Drop either or
both during training so the controls use the same weights.
"""

import torch
from torch import nn
import torch.nn.functional as F
from .volume import Scene
from precision.scaleup import frozen
from precision.viewer import Model
from ..native import objective
from ..train_appearance import surface_loss
from ..inclination import OneView
from ..hybrid import load_hybrid
from ..depth import load_depth
from .common import load, train
from .panel import angles
from . import SEED
from ..correction import load_correction
from ..scenes import basis
from .adapter import Adapter


class Fusion(Adapter):
    def __init__(self):
        super().__init__(123)
        self.volume = nn.Sequential(nn.Conv3d(11, 32, 1), nn.SiLU(), nn.Conv3d(32, 48, 1, bias=False))
        nn.init.zeros_(self.volume[-1].weight)

    def transform(self, field, camera):
        # The volume is stored Z,Y,X, oriented to source yaw only.
        with torch.autocast("cuda", enabled=False):
            rot = basis(field.new_tensor([[camera[0], 0.0]]))
            coords = (rot @ self.xyz).transpose(1, 2).reshape(1, 64, 64, 64, 3) / 1.08
            sampled = F.grid_sample(field, coords, align_corners=False)
        return self.volume(sampled.contiguous(memory_format=torch.channels_last_3d))


def features(scene, depth, rgb, camera):
    targets = angles(camera)
    z, v = scene.features(rgb.movedim(-1, 1), rgb.new_tensor([camera]), rgb.new_tensor([targets]), depth)
    return z, v, targets


def run():
    torch.cuda.set_per_process_memory_fraction(0.39)
    torch.manual_seed(SEED)
    model = Model("cuda")
    net = Fusion()
    net.refine.load_state_dict(load_correction("one.pt", "cpu")[0].state_dict())
    shape, done = load_hybrid("native.pt")
    assert done == 6000
    scene = load(Scene(), "surfaceplus", expected=18000)
    depth = load_depth()
    source = OneView()

    def loss(net, batch, i):
        rgb, cams, target, novel, reference = source.sample(batch[0], i + 30000)
        with torch.no_grad():
            coarse, maps = frozen(model, rgb, cams)
            raw = shape(coarse, rgb, cams, maps)
            z, v, targets = features(scene, depth, rgb, cams[0])
        if i % 10 in (0, 1, 2):
            z = None
        if i % 10 in (0, 3, 4, 5):
            v = None
        if i % 10 == 6:
            z, targets = z[:2], targets[:2]
        field = net(raw, rgb, cams[0], z, targets, v)
        value, terms = objective(field, target, novel, reference, i)
        return value + 0.44 * surface_loss(field, target), terms

    train("fusion", net, loss, 1, 1, 0.00032, read=list)


if __name__ == "__main__":
    run()
