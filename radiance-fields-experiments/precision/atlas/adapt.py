"""Adapt patch matching to actual mesh renders, reusing the image-framing cache."""

import time
import numpy as np
import torch
from . import SEED, WORK
from .native import keys
from .expand import EXTRA
from .scenes import BG
from .framing import warp, invert
from .pose import load_pose, fit_loss
from .report import publish


def samples(images, frames, cams, index, count, rng):
    n = len(index)
    device = "cuda"
    rgb = torch.as_tensor(images[index, :count], device=device).float() / 255
    params = torch.as_tensor(frames[index, :count], device=device)
    truth = torch.as_tensor(cams[index, :count], device=device).clone()
    labels = torch.full((n, count), 3, device=device)
    standard = (truth[:, 0, 0] - 139).abs() < 0.001
    labels[standard, : min(count, 3)] = torch.arange(min(count, 3), device=device)
    # Independent framing and exposure variation.
    scale = rng.uniform(0.005, 0.11)
    params += torch.randn_like(params) * scale * params.new_tensor([0.45, 0.45, 0.7])
    params[..., 2].clamp_min_(0.12)
    rgb = warp(rgb.flatten(0, 1), invert(params.flatten(0, 1)), 64).reshape_as(rgb)
    bg = rgb.new_tensor(BG)
    rgb = ((rgb - bg) * (0.82 + 0.36 * torch.rand((n, count, 1, 1, 3), device=device)) + bg).clamp(0, 1)
    if rng.random() < 0.4:
        # A global reflection reverses all relative yaws together.
        rgb = rgb.flip(3)
        truth[..., 0] = (-truth[..., 0]) % 360
        labels.fill_(3)
    return rgb, truth, labels


def train():
    torch.cuda.set_per_process_memory_fraction(0.34)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED + 309)
    net = load_pose(path=WORK / "matching.pt").train().to(memory_format=torch.channels_last)
    images = np.load(WORK / "framing.npy", mmap_mode="r")
    frames = np.load(WORK / "framing-targets.npy")
    cameras = []
    for key in keys():
        with np.load(EXTRA / (key + ".npz")) as row:
            cameras.append(row["cams"])
    cams = np.stack(cameras)
    assert len(images) == len(cams) == 12000
    opt = torch.optim.AdamW(net.parameters(), lr=0.00021, weight_decay=0.03)
    batch = 16
    batches = len(images) // batch
    total = 12 * batches
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.00021, total_steps=total, pct_start=0.12)
    start = time.monotonic()
    for step in range(total):
        if step % batches == 0:
            order = rng.permutation(len(images)).reshape(-1, batch)
        count = int(rng.choice([2, 3, 4, 5], p=[0.1, 0.24, 0.18, 0.48]))
        x, angles, labels = samples(images, frames, cams, order[step % batches], count, rng)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = fit_loss(net, x, angles, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        s = step + 1
        if s % 100 == 0 or s <= 5:
            print(s, round(float(loss), 4), round((time.monotonic() - start) / s, 4), flush=True)
        if s % 750 == 0:
            torch.save(dict(kind="matching", step=s, state=net.state_dict()), WORK / "adapt.tmp")
            (WORK / "adapt.tmp").replace(WORK / "adapt.pt")
            publish(
                f"Fitting cameras to native renders with independent framing and exposure · {s:,} of {total:,} updates."
            )


if __name__ == "__main__":
    train()
