"""Fine-tune the geometry and native detail streams together using fresh source angles."""

import time
import numpy as np
import torch
from torch.nn import functional as F
from . import SEED, WORK
from .scenes import hashes, HOLDOUT, NTRAIN
from .train import example, Model, frozen
from .refine import loss, loss_terms
from .hybrid import Hybrid
from .report import publish


def occupancy(field, target):
    # Supervise both optical scales. A mass concentrated into one subcell and a
    # diffuse cloud have different penalties even if their ray integrals agree.
    a = target[..., 3]
    p = field[..., 3]
    mass = a.sum().clamp_min(512)
    q = 1 - (1 - p).square()
    fine = 1 - 2 * (q * a).sum() / (q.sum() + a.sum()).clamp_min(1)
    soft = torch.sigmoid((p - 0.31) * 18)
    sharp = 1 - 2 * (soft * a).sum() / (soft.sum() + a.sum()).clamp_min(1)
    down = F.max_pool3d(a[:, None], 2)
    coarse = F.max_pool3d(q[:, None], 2)
    volume = 1 - 2 * (down * coarse).sum() / (down.sum() + coarse.sum()).clamp_min(1)
    return fine + 0.6 * sharp + 0.8 * volume


def train():
    torch.cuda.set_per_process_memory_fraction(0.55)
    torch.manual_seed(SEED)
    base = Model("cuda")
    net = Hybrid().train()
    net.depth.eval()
    keys = hashes()[HOLDOUT:]
    assert len(keys) == NTRAIN
    rng = np.random.default_rng(SEED + 975)
    rng.shuffle(keys)
    total = NTRAIN // 2
    opt = torch.optim.AdamW(
        [{"params": net.detail.parameters()}, {"params": net.geometry.parameters()}], weight_decay=0.01
    )
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, [0.0002, 0.00065], total_steps=total, pct_start=0.06)
    path = WORK / "hybrid.pt"
    start = 0
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(saved["state"], strict=False)
        opt.load_state_dict(saved["optimizer"])
        lr.load_state_dict(saved["lr"])
        start = saved["step"]
    print(sum(p.numel() for p in net.parameters() if p.requires_grad), "trainable", flush=True)
    t0 = time.monotonic()
    stats = []
    for step in range(start, total):
        opt.zero_grad(set_to_none=True)
        for i in (step * 2, step * 2 + 1):
            rgb, cams, target, novel = example([keys[i]], i + 60000, "cuda")
            coarse, depths = frozen(base, rgb, cams)
            field = net(coarse, rgb, cams, depths)
            terms = loss_terms(field, target, novel)
            occ = occupancy(field, target)
            objective = loss(terms) + 2.2 * occ
            (objective / 2).backward()
            stats.append(torch.stack([objective, occ, *terms]).detach())
            del field, target, terms, objective, occ
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        s = step + 1
        if s <= 5 or s % 50 == 0:
            print(
                s,
                np.round(torch.stack(stats).mean(0).tolist(), 3),
                round(float(norm), 2),
                round((time.monotonic() - t0) / (s - start), 3),
                round(torch.cuda.max_memory_reserved() / 1e9, 2),
                flush=True,
            )
            stats = []
        if s % 250 == 0 or s == 10:
            torch.save(
                dict(state=net.state(), optimizer=opt.state_dict(), lr=lr.state_dict(), step=s),
                WORK / "hybrid.tmp",
            )
            (WORK / "hybrid.tmp").replace(path)
            if s in (1000, 2500):
                torch.save(dict(state=net.state(), step=s), WORK / f"hybrid{s}.pt")
            msg = f"Depth fusion · {s:,} of {total:,} updates on {2*s:,} originals. Training 3D context and native texture together."
            publish(msg)
            print(msg, flush=True)


if __name__ == "__main__":
    train()
