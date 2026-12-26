"""Train an independent geometry prior with native voxel and withheld-view supervision."""

import argparse
import time
import numpy as np
import torch
from . import SEED, WORK
from .train import example
from .scenes import hashes, HOLDOUT, NTRAIN
from .report import publish
from .refine import loss_terms, loss
from .direct import Direct


def train(args):
    torch.cuda.set_per_process_memory_fraction(0.55)
    torch.manual_seed(SEED)
    net = Direct().cuda()
    keys = hashes()[HOLDOUT:]
    assert len(keys) == NTRAIN
    order = np.random.default_rng(SEED + 50).permutation(keys).tolist()
    total = NTRAIN // 2
    opt = torch.optim.AdamW(net.parameters(), lr=0.00085, weight_decay=0.01)
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, 0.00085, total_steps=total, pct_start=0.05)
    path = WORK / "direct.pt"
    start = 0
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(saved["state"])
        opt.load_state_dict(saved["optimizer"])
        lr.load_state_dict(saved["lr"])
        start = saved["step"]
    print("parameters", sum(p.numel() for p in net.parameters()), "starting", start, flush=True)
    recent = []
    t0 = time.monotonic()
    for step in range(start, args.limit or total):
        opt.zero_grad(set_to_none=True)
        for i in [2 * step, 2 * step + 1]:
            rgb, cams, target, novel = example([order[i]], i + 40000, "cuda")
            field = net(rgb, cams)
            terms = loss_terms(field, target, novel)
            total_loss = loss(terms)
            (total_loss / 2).backward()
            recent.append(terms.detach())
            del field, target, terms, total_loss
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        s = step + 1
        if s <= 5 or s % 50 == 0:
            avg = (time.monotonic() - t0) / (s - start)
            terms = torch.stack(recent).mean(0)
            print(
                s,
                round(float(loss(terms)), 4),
                np.round(terms.tolist(), 4),
                round(float(norm), 3),
                round(avg, 3),
                round(torch.cuda.max_memory_reserved() / 1e9, 3),
                flush=True,
            )
            recent = []
        if s % 250 == 0 or s == 10 or s == args.limit:
            torch.save(
                dict(state=net.state_dict(), step=s, optimizer=opt.state_dict(), lr=lr.state_dict()),
                WORK / "direct.tmp",
            )
            (WORK / "direct.tmp").replace(path)
            if s in (1000, 2500):
                torch.save(dict(state=net.state_dict(), step=s), WORK / f"direct{s}.pt")
            msg = f"Direct 128³ decoder · {s:,} of {total:,} updates · {2*s:,} originals. No Atlas-64 geometry input."
            publish(msg)
            print(msg, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    train(p.parse_args())
