"""Independent passes of randomly sampled image collections, each original once per pass."""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from . import WORK, SEED
from .scenes import draw, load, hashes, RIG, BG, HOLDOUT, NTRAIN
from .pose import Poses, fit_loss


def batch(points, device, rng, standard=None, augment=1.0):
    n = len(points)
    xyz = torch.as_tensor(np.concatenate(points), device=device)
    owner = torch.as_tensor(np.repeat(np.arange(n), [len(p) for p in points]), device=device)
    a = rng.uniform([0, -45], [360, 65], size=(n, 4, 2))
    lab = np.full((n, 4), 3)
    for i in range(n // 2 if standard is None else standard):
        a[i, :3] = RIG
        lab[i, :3] = np.arange(3)
        if i % 2:
            a[i, :3] += rng.normal(0, 2, (3, 2))
    cams = torch.as_tensor(a, dtype=torch.float32, device=device)
    labels = torch.as_tensor(lab, device=device)
    render = draw(xyz, cams, 128, owner).flatten(0, 1).movedim(-1, 1)
    bg = render.new_tensor(BG)[None, :, None, None]
    shift = (torch.rand((4 * n, 2, 1), device=device) - 0.5) * (0.06 * augment)
    scale = 1 + (torch.rand((4 * n, 1, 1), device=device) - 0.5) * (0.12 * augment)
    affine = torch.cat([torch.eye(2, device=device)[None] * scale, shift], 2)
    grid = F.affine_grid(affine, render.shape, align_corners=False)
    image = F.grid_sample(render - bg, grid, align_corners=False)
    image = F.avg_pool2d(image, 2) * (torch.rand((n * 4, 3, 1, 1), device=device) * 0.45 + 0.8) + bg
    return image.movedim(1, -1).view(n, 4, 64, 64, 3), cams, labels


def train(epochs, bs):
    assert NTRAIN % bs == 0
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    torch.cuda.set_per_process_memory_fraction(0.46)
    net = Poses().to("cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0015, epochs * NTRAIN // bs, pct_start=0.09)
    start = time.monotonic()
    step = 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        for epoch in range(epochs):
            keys = []
            for i in range(0, NTRAIN, bs):
                if i + bs > len(keys):
                    while True:
                        keys = hashes()[HOLDOUT:]
                        if len(keys) >= min(i + 480, NTRAIN):
                            break
                        time.sleep(15)
                    if epoch:
                        rng.shuffle(keys)
                points = list(pool.map(load, keys[i : i + bs]))
                images, cams, labels = batch(points, "cuda", rng)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss = fit_loss(net, images, cams, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
                opt.step()
                schedule.step()
                step += 1
                if step in (1, 10) or step % 100 == 0:
                    print(
                        step,
                        float(loss),
                        round(time.monotonic() - start, 1),
                        torch.cuda.max_memory_reserved() / 1e9,
                        flush=True,
                    )
                if step % 500 == 0 or i + bs == NTRAIN:
                    torch.save(dict(state=net.state_dict(), step=step, examples=bs * step), WORK / "pose.tmp")
                    os.replace(WORK / "pose.tmp", WORK / "pose.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=12)
    args = p.parse_args()
    train(args.epochs, args.batch)
