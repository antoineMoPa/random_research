"""Full Atlas-128 pass. One original per source file plus independent synthetic pairs."""

import argparse
import hashlib
import json
import time
import numpy as np
import torch
from precision.scaleup import Model, frozen
from . import SEED, WORK
from .scenes import HOLDOUT, NTRAIN, scene, hashes, draw, cameras, densify
from .refine import Atlas128, loss_terms, loss
from .report import publish

MIX = 8000
STEPS = (NTRAIN + MIX) // 2


def schedule(keys):
    rng = np.random.default_rng(SEED)
    originals = [(key,) for key in keys]
    mixed = []
    while len(mixed) < MIX:
        shuffled = rng.permutation(len(keys))
        mixed.extend((keys[i], keys[j]) for i, j in shuffled.reshape(-1, 2))
    combined = originals + mixed[:MIX]
    rng.shuffle(combined)
    return combined


def example(keys, index, device):
    rng = np.random.default_rng(SEED + index)
    p = torch.as_tensor(scene(keys, SEED + index), device=device)
    n = int(rng.choice([1, 2, 3, 4, 5], p=[0.24, 0.14, 0.37, 0.17, 0.08]))
    standard = n == 1 or (n == 3 and rng.random() < 0.62)
    angles = cameras(rng, n, standard)
    rgb = draw(p, torch.as_tensor(angles[None], device=device), 256)[0]
    # Sample modest misalignment and occasional outlier views. Labels supervise the
    # renderer, while the reconstruction head sees imperfect camera estimates.
    jitter = 0 if standard and rng.random() < 0.7 else rng.choice([2, 5, 12])
    cams = angles + rng.normal(size=angles.shape) * jitter
    cams[:, 1] = cams[:, 1].clip(-80, 80)
    cams[:, 0] %= 360
    novel = rng.uniform([0, -40], [360, 70]).tolist()
    return rgb, cams.tolist(), densify(p), novel


def train(args):
    torch.cuda.set_per_process_memory_fraction(0.51)
    torch.manual_seed(SEED)
    model = Model("cuda")
    head = Atlas128().to("cuda")
    opt = torch.optim.AdamW(head.parameters(), lr=0.001)
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0013, total_steps=STEPS, pct_start=0.06)
    all_ids = hashes()
    keys = all_ids[HOLDOUT:]
    if not args.check:
        assert len(keys) == NTRAIN
    keys = keys[: len(keys) // 2 * 2]
    work = schedule(keys)
    digest = hashlib.sha256(json.dumps(work).encode()).hexdigest()
    start = 0
    elapsed = 0
    path = WORK / "atlas128.pt"
    if path.exists() and not args.check:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert digest == saved["schedule"]
        head.load_state_dict(saved["state"])
        opt.load_state_dict(saved["optimizer"])
        lr.load_state_dict(saved["lr"])
        start = saved["step"]
        elapsed = saved["seconds"]
    count = args.check or STEPS
    report_every = 250
    print("schedule", len(keys), len(work), digest, "parameters", sum(p.numel() for p in head.parameters()))
    t0 = time.monotonic()
    recent = []
    for step in range(start, count):
        opt.zero_grad(set_to_none=True)
        for i in [2 * step, 2 * step + 1]:
            rgb, cams, target, novel = example(work[i], i, "cuda")
            coarse, depths = frozen(model, rgb, cams)
            field = head(coarse, rgb, cams, args.tile, depths)
            terms = loss_terms(field, target, novel)
            (loss(terms) / 2).backward()
            recent.append(terms.detach())
            del field, coarse, target, rgb, depths, terms
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        if not args.check:
            opt.step()
            lr.step()
        s = step + 1
        if args.check or s <= 4 or s % 50 == 0:
            terms = torch.stack(recent).mean(0)
            recent = []
            avg = (time.monotonic() - t0) / (s - start)
            print(
                s,
                round(float(loss(terms)), 4),
                np.round(terms.tolist(), 4),
                round(float(norm), 3),
                round(avg, 3),
                round(torch.cuda.max_memory_reserved() / 1e9, 3),
                flush=True,
            )
        if not args.check and (s % report_every == 0 or s == STEPS or s == 20):
            seconds = elapsed + time.monotonic() - t0
            torch.save(
                dict(
                    state=head.state_dict(),
                    optimizer=opt.state_dict(),
                    lr=lr.state_dict(),
                    schedule=digest,
                    step=s,
                    seconds=seconds,
                    tile=args.tile,
                ),
                WORK / "train.tmp",
            )
            (WORK / "train.tmp").replace(path)
            if s in (2500, 5000):
                from shutil import copyfile

                copyfile(path, WORK / f"step{s}.pt")
            originals = sum(len(item) == 1 for item in work[: 2 * s])
            msg = f"Atlas-128 · {s:,} of {STEPS:,} updates · {originals:,} originals and {2*s-originals:,} mixed scenes processed."
            print(msg, flush=True)
            publish(msg)
    if not args.check:
        publish("Full Atlas-128 pass complete. Evaluating the frozen controls and the new decoder.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--check", type=int, default=0, help="Dry forward/backward batches with no optimizer update"
    )
    p.add_argument("--tile", type=int, default=24)
    train(p.parse_args())
