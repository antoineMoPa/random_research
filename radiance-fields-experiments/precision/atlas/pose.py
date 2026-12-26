"""Learn absolute elevation and relative azimuth from all pairs in an unordered set."""

import hashlib
import itertools
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .scenes import BG, RIG
from . import WORK

YAW = 36
PITCH = 25


class Poses(nn.Module):
    def __init__(self):
        super().__init__()
        features = []
        c = 4
        for d in (32, 48, 64, 96):
            features += [
                nn.Conv2d(c, d, 3, 2, 1, bias=False),
                nn.BatchNorm2d(d),
                nn.SiLU(),
                nn.Conv2d(d, d, 3, 1, 1, bias=False),
                nn.BatchNorm2d(d),
                nn.SiLU(),
            ]
            c = d
        self.backbone = nn.Sequential(*features)
        self.project = nn.Sequential(nn.Linear(96 * 4 * 4, 192), nn.LayerNorm(192), nn.SiLU())
        self.pair = nn.Sequential(
            nn.Linear(192 * 2 + 256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 192), nn.SiLU()
        )
        self.relative = nn.Linear(192, YAW)
        self.single = nn.Sequential(nn.Linear(192 * 2, 192), nn.SiLU(), nn.Linear(192, PITCH + 4))

    def forward(self, rgb):
        b, v = rgb.shape[:2]
        x = rgb.flatten(0, 1).movedim(-1, 1)
        x = F.adaptive_avg_pool2d(x, (64, 64))
        x = x - x.new_tensor(BG)[None, :, None, None]
        mask = (x.abs().amax(1, keepdim=True) * 25).clamp_max(1)
        enc = self.backbone(torch.cat([x * 3, mask], 1))
        fmap = F.normalize(enc.float().reshape(b, v, 96, 16), dim=2)
        corr = fmap[:, :, None].transpose(-1, -2) @ fmap[:, None]
        own = self.project(enc.flatten(1)).reshape(b, v, -1)
        a = own[:, :, None].expand(-1, -1, v, -1)
        pair = self.pair(torch.cat((a, a.transpose(1, 2), corr.flatten(3) * 4), -1))
        single = self.single(torch.cat([own, pair.mean(2)], -1)).float()
        return single[..., :PITCH], single[..., PITCH:], self.relative(pair).float()


def fit_loss(net, images, cams, rig):
    pitch, label, rel = net(images)
    target = (cams[..., 1] / 5 + 10).round().long().clamp(0, PITCH - 1)
    yaw = cams[..., 0]
    delta = ((yaw[:, None] - yaw[:, :, None]) / 10).round().long() % YAW
    i, j = torch.triu_indices(yaw.shape[1], yaw.shape[1], 1, device=yaw.device)
    i, j = torch.cat([i, j]), torch.cat([j, i])
    relative = sum(
        w * F.cross_entropy(rel[:, i, j].flatten(0, 1), ((delta[:, i, j] + off) % YAW).flatten())
        for off, w in ((0, 0.6), (-1, 0.2), (1, 0.2))
    )
    return (
        relative
        + F.cross_entropy(pitch.flatten(0, 1), target.flatten())
        + 0.65 * F.cross_entropy(label.flatten(0, 1), rig.flatten(), weight=label.new_tensor([2, 2, 2, 0.5]))
    )


class Ensemble(nn.Module):
    """Pool logits from two independently calibrated render domains."""

    def __init__(self, net, adapted):
        super().__init__()
        self.net = net
        self.adapted = adapted

    def forward(self, rgb):
        if rgb.shape[1] == 1:
            return self.adapted(rgb)
        return tuple(torch.lerp(a, b, 0.48) for a, b in zip(self.net(rgb), self.adapted(rgb), strict=True))


def load_pose(device="cuda", path=WORK / "pose.pt"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("kind") == "matching":
        from .matching import Matching

        net = Matching()
    else:
        net = Poses()
    net.load_state_dict(saved["state"])
    return net.to(device).eval()


def ordered(rgb):
    keys = {
        hashlib.sha256(im.tobytes()).digest(): i
        for i, im in enumerate((rgb * 255).round().byte().cpu().numpy())
    }
    return [keys[k] for k in sorted(keys)]


@torch.inference_mode()
def predict(net, rgb):
    """Canonical order from the image bytes. Keep a fixed gauge for unknown azimuth."""
    ids = ordered(rgb)
    pitch, rig, rel = net(rgb[ids][None])
    n = len(ids)
    elev = (pitch.softmax(-1) @ torch.arange(-50, 75, 5, device=rgb.device, dtype=torch.float32))[0].tolist()
    scores = rig[0].log_softmax(-1).cpu().numpy()
    rel = rel[0].log_softmax(-1).cpu().numpy()
    if n == 1:
        return ids, [RIG[0]]
    if n == 3:

        def quality(p):
            return sum(scores[k, i] for i, k in enumerate(p)) + 0.25 * sum(
                rel[p[i], p[j], round((RIG[j][0] - RIG[i][0]) / 10) % YAW]
                for i in range(3)
                for j in range(3)
                if i != j
            )

        best = max(itertools.permutations(range(3)), key=quality)
        if sum(scores[k, i] - scores[k, 3] for i, k in enumerate(best)) > 0:
            return [ids[k] for k in best], list(RIG)
    # Pairwise likelihood synchronization, fixing one gauge. Multiple starts for symmetric objects.
    likelihood = rel + rel.transpose(1, 0, 2)[:, :, (-np.arange(YAW)) % YAW]
    anchor = int(np.argmax(elev))
    grid = np.arange(YAW)
    others = np.arange(n)

    def solve(start):
        y = likelihood[start].argmax(1)
        y[start] = 0
        for _ in range(4):
            for k in others:
                if k == start:
                    continue
                j = others[others != k]
                y[k] = likelihood[j[:, None], k, (grid - y[j, None]) % YAW].sum(0).argmax()
        score = likelihood[others[:, None], others, (y[None] - y[:, None]) % YAW].sum()
        return score, (y - y[anchor]) % YAW

    yaw = max((solve(k) for k in others), key=lambda item: item[0])[1]
    order = [anchor] + [i for i in others if i != anchor]
    return [ids[k] for k in order], [((139 + int(yaw[k]) * 10) % 360, elev[k]) for k in order]
