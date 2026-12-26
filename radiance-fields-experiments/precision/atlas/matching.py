"""Relative camera estimation by patch correlations and symmetric graph messages."""

import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from . import SEED, WORK
from .pose import PITCH, YAW, fit_loss
from .scenes import BG, hashes, load, HOLDOUT
from .train_pose import batch
from .report import publish


def stage(c, d):
    return nn.Sequential(
        nn.Conv2d(c, d, 3, 2, 1, bias=False),
        nn.BatchNorm2d(d),
        nn.SiLU(),
        nn.Conv2d(d, d, 3, padding=1, bias=False),
        nn.BatchNorm2d(d),
        nn.SiLU(),
    )


def mlp(c, d):
    return nn.Sequential(nn.Linear(c, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d), nn.SiLU())


class Matching(nn.Module):
    def __init__(self):
        super().__init__()
        self.patches = nn.Sequential(stage(4, 32), stage(32, 64), stage(64, 96))
        self.object = nn.Sequential(stage(96, 144), nn.Flatten(), mlp(144 * 16, 192))
        self.match = mlp(4096, 256)
        self.init_pair = mlp(256 + 384, 256)
        self.project = mlp(192 + 256, 192)
        self.update = mlp(256 + 384, 256)
        self.pitch = mlp(192 + 256, 128)
        self.single = nn.Linear(128, PITCH + 4)
        self.pair = nn.Linear(256, YAW)

    @staticmethod
    def fuse(v, pairs):
        n = v.shape[1]
        a = v[:, :, None].expand(-1, -1, n, -1)
        return torch.cat([a, a.transpose(1, 2), pairs], -1)

    def forward(self, rgb):
        b, n = rgb.shape[:2]
        x = F.adaptive_avg_pool2d(rgb.flatten(0, 1).movedim(-1, 1), (64, 64))
        x = x - x.new_tensor(BG)[None, :, None, None]
        mask = (x.abs().amax(1, keepdim=True) * 25).clamp_max(1)
        feat = self.patches(torch.cat([x * 3, mask], 1))
        patches = F.normalize(feat.float(), dim=1).reshape(b, n, 96, 64)
        corr = patches[:, :, None].transpose(-1, -2) @ patches[:, None]
        m = self.match(corr.flatten(3))
        obj = self.object(feat).view(b, n, -1)
        edge = self.init_pair(self.fuse(obj, m))
        obj = obj + self.project(torch.cat([obj, edge.mean(2)], -1))
        edge = edge + self.update(self.fuse(obj, edge))
        view = self.single(self.pitch(torch.cat([obj, edge.mean(2)], -1))).float()
        return view[..., :PITCH], view[..., PITCH:], self.pair(edge).float()


def train(epochs=12):
    torch.cuda.set_per_process_memory_fraction(0.42)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED + 600)
    keys = hashes()[HOLDOUT:]
    bs = 12
    steps = epochs * (len(keys) // bs)
    net = Matching().to("cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.03)
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, 0.001, total_steps=steps, pct_start=0.075)
    t0 = time.monotonic()
    step = 0
    print("parameters", sum(p.numel() for p in net.parameters()), flush=True)
    publish(
        "Training camera estimation with 8 × 8 patch correlations and two passes of messages between views."
    )
    for epoch in range(epochs):
        rng.shuffle(keys)
        for i in range(0, len(keys), bs):
            points = [load(key) for key in keys[i : i + bs]]
            x, cams, labels = batch(points, "cuda", rng, standard=3, augment=0.55)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = fit_loss(net, x, cams, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            lr.step()
            step += 1
            if step in (1, 5) or step % 100 == 0:
                print(
                    step,
                    round(float(loss), 4),
                    round((time.monotonic() - t0) / step, 4),
                    round(torch.cuda.max_memory_reserved() / 1e9, 3),
                    flush=True,
                )
            if step % 1000 == 0:
                torch.save(dict(kind="matching", step=step, state=net.state_dict()), WORK / "matching.tmp")
                (WORK / "matching.tmp").replace(WORK / "matching.pt")
                publish(
                    f"Camera patch matching · {step:,} of {steps:,} updates · {epoch+1} passes over 12,000 originals."
                )


if __name__ == "__main__":
    train()
