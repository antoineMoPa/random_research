"""Use synthetic color residuals as a separate, optional signal in the 128³ decoder."""

import torch
from torch import nn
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
from .fusion import Fusion
from .volume import Scene, join
from .common import BG


class Joint(Fusion):
    def __init__(self):
        super().__init__()
        self.aux = nn.Conv3d(120, 48, 1, bias=False)
        self.tint = nn.Sequential(nn.Conv3d(38, 12, 1), nn.SiLU(), nn.Conv3d(12, 6, 1))
        for m in [self.aux, self.tint[-1]]:
            nn.init.zeros_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def inputs(scene, depth, rgb, camera):
    targets = angles(camera)
    field, info, x, z = scene.encode(
        rgb.movedim(-1, 1), rgb.new_tensor([camera]), rgb.new_tensor([targets]), depth
    )
    pred = scene.decode(info, x, z).movedim(1, -1)
    generated = torch.where(pred[..., 3:] > 0.45, pred[..., :3], rgb.new_tensor(BG))
    return torch.cat([info[:, :11], join(x, z).float()], 1), field, targets, generated, pred


def run():
    torch.cuda.set_per_process_memory_fraction(0.39)
    torch.manual_seed(SEED)
    model = Model("cuda")
    net = Joint()
    state = load(Fusion(), "fusion", "cpu", expected=12000)
    missing, unused = net.load_state_dict(state.state_dict(), strict=False)
    assert not unused and all(n.startswith(("aux.", "tint.")) for n in missing)
    shape, done = load_hybrid("native.pt")
    assert done == 6000
    scene = load(Scene(), "surfaceplus", expected=18000)
    depth = load_depth()
    source = OneView()

    def loss(net, batch, i):
        rgb, cams, target, novel, reference = source.sample(batch[0], i + 42000)
        with torch.no_grad():
            coarse, maps = frozen(model, rgb, cams)
            raw = shape(coarse, rgb, cams, maps)
            z, v, targets, generated, _ = inputs(scene, depth, rgb, cams[0])
        if i % 10 == 0:
            generated = None
        field = net(raw, rgb, cams[0], z, targets, v, generated)
        value, terms = objective(field, target, novel, reference, i)
        return value + 0.44 * surface_loss(field, target), terms

    train("joint", net, loss, 1, 1, 0.00022, read=list)


if __name__ == "__main__":
    run()
