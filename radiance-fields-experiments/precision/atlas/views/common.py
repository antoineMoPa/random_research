"""Shared training utilities. Keep source selection stable across restarts."""

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..scenes import BG
from ..native import keys, EXTRA
from . import ROOT, SEED


def block(c, d, s=1):
    return nn.Sequential(
        nn.Conv2d(c, d, 3, s, 1, bias=False),
        nn.GroupNorm(8, d),
        nn.SiLU(),
        nn.Conv2d(d, d, 3, padding=1, bias=False),
        nn.GroupNorm(8, d),
        nn.SiLU(),
    )


def up(c, d):
    return nn.Sequential(nn.Conv2d(c, d * 4, 3, padding=1), nn.PixelShuffle(2), nn.GroupNorm(8, d), nn.SiLU())


def render(out):
    color = out[:, :3].sigmoid()
    mask = out[:, 3:].sigmoid()
    return torch.cat([torch.lerp(out.new_tensor(BG)[None, :, None, None], color, mask), mask], 1)


def quality(pred, target):
    a = target[:, 3:]
    area = a.sum().clamp_min(64)
    e = pred[:, :3] - target[:, :3]
    fg = (e.abs().mean(1, keepdim=True) * a).sum() / area
    outline = (pred[:, 3:] - a).abs().sum() / area
    edge = e - F.avg_pool2d(e, 5, 1, 2)
    detail = (edge.abs().mean(1, keepdim=True) * a).sum() / area
    return torch.stack([fg, outline, detail])


def images(ids):
    views = []
    angles = []
    for key in ids:
        with np.load(EXTRA / (key + ".npz")) as data:
            views.append(data["views"])
            angles.append(data["cams"])
    return np.stack(views), np.stack(angles)


def tensors(pair):
    data, cams = pair
    image = torch.as_tensor(data, device="cuda").float() / 255
    image[..., :3] = torch.where(image[..., 3:] > 0, image[..., :3], image.new_tensor(BG))
    return image.movedim(-1, 2), torch.as_tensor(cams, device="cuda")


def load(net, name, device="cuda", expected=None):
    checkpoint = torch.load(ROOT / (name + ".pt"), map_location="cpu", weights_only=True)
    if expected and checkpoint["step"] != expected:
        raise ValueError(f"{name} incomplete")
    net.load_state_dict(checkpoint["weights"])
    return net.to(device).eval().requires_grad_(False)


def train(name, model, loss, epochs, batch, rate, read=images, limit=None, save_every=500, bank=None):
    from ..report import publish

    torch.cuda.set_per_process_memory_fraction(0.39)
    torch.manual_seed(SEED)
    model = model.cuda()
    ids = keys() if bank is None else bank
    assert len(ids) % batch == 0
    signature = hashlib.sha256("".join(ids).encode()).hexdigest()
    batches = len(ids) // batch
    total = epochs * batches
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=total, pct_start=0.08)
    path = ROOT / (name + ".pt")
    start = 0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert state["signature"] == signature and state["total"] == total
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if hasattr(loss, "restore"):
            loss.restore(state["critic"])
        start = state["step"]
    stop = total if limit is None else limit
    if not 0 <= stop <= total:
        raise ValueError(f"Training limit must be within 0 and {total}")
    print(name, start, total, sum(p.numel() for p in model.parameters()), flush=True)

    def order():
        for epoch in range(start // batches, epochs):
            indices = np.random.default_rng(SEED + epoch).permutation(len(ids)).reshape(-1, batch)
            for k, row in enumerate(indices):
                s = epoch * batches + k
                if start <= s < stop:
                    yield [ids[i] for i in row]

    def status(step):
        return f"One image to three views · {name} · {step:,} of {total:,} updates on 12,000 meshes. The live baseline remains frozen."

    publish(status(start))
    t0 = time.monotonic()
    recent = []
    with ThreadPoolExecutor(max_workers=1) as worker:
        work = order()
        future = None
        for i in range(start, stop):
            data = read(next(work)) if future is None else future.result()
            if i + 1 < stop:
                future = worker.submit(read, next(work))
            optimizer.zero_grad(set_to_none=True)
            value, metrics = loss(model, data, i)
            value.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            recent.append(torch.cat([value.detach()[None], metrics.detach()]))
            step = i + 1
            if step - start < 6 or step % 50 == 0:
                print(
                    step,
                    np.round(torch.stack(recent).mean(0).tolist(), 5),
                    round(float(norm), 3),
                    round((time.monotonic() - t0) / (step - start), 4),
                    round(torch.cuda.max_memory_reserved() / 1e9, 2),
                    flush=True,
                )
                recent = []
            if step % save_every == 0 or step == stop or step in (20, total // 4, total // 2):
                state = dict(
                    weights=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    step=step,
                    total=total,
                    signature=signature,
                )
                if hasattr(loss, "snapshot"):
                    state["critic"] = loss.snapshot()
                torch.save(state, path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
                if step in (total // 4, total // 2):
                    torch.save(dict(weights=model.state_dict(), step=step), ROOT / f"{name}-{step}.pt")
                publish(status(step))
