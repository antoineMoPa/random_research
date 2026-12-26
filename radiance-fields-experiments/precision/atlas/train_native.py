"""Mesh-accurate training with an otherwise identical point-input control."""

import argparse
import time
import hashlib
import numpy as np
import torch
from . import SEED, WORK
from .train import Model, frozen
from .scenes import draw
from .native import keys, native_sample, objective, read
from .hybrid import load_hybrid
from .report import publish


def run(mode, limit):
    torch.cuda.set_per_process_memory_fraction(0.53)
    torch.manual_seed(SEED)
    model = Model("cuda")
    if mode == "robust":
        from .robust import Collections

        source = Collections()
    net, previous = load_hybrid("native.pt" if mode == "robust" else "hybrid.pt")
    assert previous == 6000
    net.geometry.requires_grad_(True).train()
    net.detail.requires_grad_(True).train()
    order = keys()
    np.random.default_rng(SEED + (777 if mode == "robust" else 122)).shuffle(order)
    digest = hashlib.sha256("".join(order).encode()).hexdigest()
    opt = torch.optim.AdamW(
        [{"params": net.detail.parameters()}, {"params": net.geometry.parameters()}], weight_decay=0.01
    )
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, [0.00022, 0.00034], len(order) // 2, pct_start=0.06)
    path = WORK / (mode + ".pt")
    start = 0
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["digest"] == digest
        net.load_state_dict(saved["state"], strict=False)
        opt.load_state_dict(saved["optimizer"])
        lr.load_state_dict(saved["lr"])
        start = saved["step"]
    print(mode, start, limit, digest, flush=True)
    t0 = time.monotonic()
    stats = []
    for step in range(start, limit):
        opt.zero_grad(set_to_none=True)
        for i in (2 * step, 2 * step + 1):
            if mode == "robust":
                rgb, cams, target, novel, reference = source.sample(order[i], i)
            else:
                rgb, cams, target, novel, reference = native_sample(order[i], i)
            if mode == "point":
                idx, values, _, gt = read(order[i])
                xyz = np.stack([idx // 16384, (idx // 128) % 128, idx % 128], 1).astype("uint8")
                points = torch.tensor(np.concatenate([xyz, values], 1), device="cuda")
                rgb = draw(points, torch.as_tensor(gt[None, : len(cams)], device="cuda"), 256)[0]
            coarse, depths = frozen(model, rgb, cams)
            field = net(coarse, rgb, cams, depths)
            value, terms = objective(field, target, novel, reference, i)
            (value / 2).backward()
            stats.append(torch.cat([value[None], terms]).detach())
            del field, target, value, terms, coarse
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
        if s % 250 == 0 or s == 10 or s == limit:
            torch.save(
                dict(
                    state=net.state(), optimizer=opt.state_dict(), lr=lr.state_dict(), step=s, digest=digest
                ),
                WORK / (mode + ".tmp"),
            )
            (WORK / (mode + ".tmp")).replace(path)
            if s in (1000, 2500):
                torch.save(dict(state=net.state(), step=s), WORK / f"{mode}{s}.pt")
            label = {
                "native": "Mesh renders",
                "point": "Point-render control",
                "robust": "Estimated poses and varied crops",
            }[mode]
            msg = f"{label} · {s:,} of {limit:,} updates · {2*s:,} source meshes. Direct supervision from withheld mesh images."
            publish(msg)
            print(msg, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["native", "point", "robust"])
    p.add_argument("--limit", type=int, default=6000)
    args = p.parse_args()
    run(args.mode, args.limit)
