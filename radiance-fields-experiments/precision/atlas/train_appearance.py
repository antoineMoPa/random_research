"""Train a sparse color decoder using original TRELLIS materials and withheld mesh renders."""

import argparse
import time
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from . import SEED, WORK
from .train import Model, frozen
from .native import keys, native_sample, ray_patches
from .hybrid import load_hybrid
from .appearance import Appearance
from .finetune import render_patches
from .surface import preserve
from .report import publish


def loss(field, target, cam, image, index, contrast=False):
    generator = torch.Generator(device=field.device).manual_seed(SEED + index)
    alpha = field[..., 3]
    weight = target[..., 3] * alpha.sqrt()
    color = ((field[..., :3] - target[..., :3]).abs().mean(-1) * weight).sum() / weight.sum().clamp_min(10.0)
    grid, truth = ray_patches(image, cam, generator, patches=96)
    rendered, mask = render_patches(field, grid)
    interior = -F.max_pool2d(-truth[:, 3:], 5, 1)
    confidence = mask * truth[:, 3:]
    diff = rendered - truth[:, :3]
    mae = (diff.abs().mean(1, keepdim=True) * confidence).sum() / confidence.sum().clamp_min(20)
    high = diff[:, :, 2:-2, 2:-2] - F.avg_pool2d(diff, 5, 1)
    detail = (high.abs().mean(1, keepdim=True) * interior).sum() / interior.sum().clamp_min(50)
    if contrast:
        # Compare the amount of contrast in corresponding *interior* patches.
        # Also constrain pixel-aligned high frequencies to avoid rewarding noise.
        def energy(x):
            residual = x[:, :, 2:-2, 2:-2] - F.avg_pool2d(x, 5, 1)
            return (residual.abs().mean(1, keepdim=True) * interior).mean((1, 2, 3))

        strength = (energy(rendered) - energy(truth[:, :3])).abs().mean()
        values = torch.stack([color, mae, detail, strength])
        return values @ values.new_tensor([2.0, 3.0, 6.0, 3.5]), values
    values = torch.stack([color, mae, detail])
    return values @ values.new_tensor([2.0, 3.0, 7.0]), values


def surface_loss(field, target):
    """Symmetric surface distance with extra weight on local sheets."""
    from precision.benchmark import thin_mask

    predicted = field[..., 3]
    truth = target[..., 3]
    sheets = thin_mask(target).float()
    weights = truth + sheets
    # Smooth occupancy in optical thickness, measured over two fine samples.
    prob = 1 - (1 - predicted).square()

    def near(x):
        return F.max_pool3d(x[:, None], 3, 1, 1)[:, 0]

    uncovered = ((1 - near(prob)) * weights).sum() / weights.sum().clamp_min(100)
    excess = (prob * (1 - near(truth))).sum() / prob.sum().clamp_min(100)
    # A soft nearest neighbor alone can reward isolated dots. Also require
    # material directly on the sheet and color agreement on its surface.
    mass = sheets.sum().clamp_min(500)
    gap = (sheets * (1 - prob)).sum() / mass
    difference = (field[..., :3] - target[..., :3]).abs().mean(-1)
    return 3.5 * uncovered + 2 * excess + gap + 0.9 * (sheets * difference).sum() / mass


def run(geometry, limit, correct=False, sheets=False, one=False, contrast=False):
    correct = correct or sheets or one
    torch.cuda.set_per_process_memory_fraction(0.50)
    torch.manual_seed(SEED)
    model = Model("cuda")
    shape, steps = load_hybrid(geometry)
    assert steps == 6000
    if correct:
        from .correction import Correction
        from .native import objective

        net = Correction().cuda()
        name = "correction"
        if one:
            from .inclination import OneView

            source = OneView()
            name = "one"
        if sheets:
            from .correction import load_correction

            parent, done = load_correction("correction.pt")
            assert done == 6000
            net.load_state_dict(parent.state_dict())
            name = "sheets"
    else:
        net = Appearance().cuda()
        name = "appearance"
        if contrast:
            from .appearance import load_appearance

            parent, done = load_appearance("appearance.pt", geometry=geometry)
            assert done == 6000
            net.load_state_dict(parent.state_dict())
            name = "contrast"
    order = keys()
    shuffle, offset, rate = {
        "contrast": (11012, 85000, 0.00052),
        "one": (8712, None, 0.00065),
        "sheets": (7054, 65000, 0.00028),
        "correction": (954, 45000, 0.00065),
        "appearance": (291, 23000, 0.003),
    }[name]
    np.random.default_rng(SEED + shuffle).shuffle(order)
    digest = hashlib.sha256("".join(order).encode()).hexdigest()
    opt = torch.optim.AdamW(net.parameters(), weight_decay=0.003)
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=len(order) // 2, pct_start=0.08)
    start = 0
    path = WORK / (name + ".pt")
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["geometry"] == geometry and saved["digest"] == digest
        net.load_state_dict(saved["state"])
        opt.load_state_dict(saved["optimizer"])
        lr.load_state_dict(saved["lr"])
        start = saved["step"]
    t0 = time.monotonic()
    stats = []
    for step in range(start, limit):
        opt.zero_grad(set_to_none=True)
        for i in (2 * step, 2 * step + 1):
            with torch.no_grad():
                rgb, cams, target, novel, reference = (
                    source.sample(order[i], i) if one else native_sample(order[i], i + offset)
                )
                coarse, depths = frozen(model, rgb, cams)
                raw = shape(coarse, rgb, cams, depths)
                base = raw if one else preserve(coarse, raw, len(cams) == 1)
                del raw
            field = net(base, rgb, cams)
            if correct:
                value, terms = objective(field, target, novel, reference, i)
                if one:
                    value = value + 0.36 * surface_loss(field, target)
                if sheets:
                    value = value + surface_loss(field, target)
            else:
                value, terms = loss(field, target, novel, reference, i, contrast)
            (value / 2).backward()
            stats.append(torch.cat([value[None], terms]).detach())
            del field, target, value, terms, base, coarse
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0 if correct else 0.3, error_if_nonfinite=True
        )
        opt.step()
        lr.step()
        s = step + 1
        if s <= 5 or s % 50 == 0:
            print(
                s,
                np.round(torch.stack(stats).mean(0).tolist(), 4),
                round(float(norm), 4),
                round((time.monotonic() - t0) / (s - start), 3),
                round(torch.cuda.max_memory_reserved() / 1e9, 2),
                flush=True,
            )
            stats = []
        if s % 250 == 0 or s == 10 or s == limit:
            torch.save(
                dict(
                    state=net.state_dict(),
                    optimizer=opt.state_dict(),
                    lr=lr.state_dict(),
                    step=s,
                    digest=digest,
                    geometry=geometry,
                ),
                WORK / (name + ".tmp"),
            )
            (WORK / (name + ".tmp")).replace(path)
            if s in (1000, 2500):
                torch.save(dict(state=net.state_dict(), step=s, geometry=geometry), WORK / f"{name}{s}.pt")
            label = (
                "Correcting voxel geometry from rendered source errors"
                if correct
                else "Learning surface colors with fixed geometry"
            )
            if sheets:
                label = "Training thin surfaces with symmetric neighborhood supervision"
            if one:
                label = "Single-view prior from arbitrary images and inferred elevation"
            if contrast:
                label = "Training local contrast on withheld mesh image patches"
            msg = f"{label} · {s:,} of 6,000 updates · {2*s:,} mesh objects."
            publish(msg)
            print(msg, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("geometry", choices=["native.pt", "robust.pt"])
    p.add_argument("--limit", type=int, default=6000)
    variants = p.add_mutually_exclusive_group()
    variants.add_argument("--correct", action="store_true")
    variants.add_argument("--sheets", action="store_true")
    variants.add_argument("--one", action="store_true")
    variants.add_argument("--contrast", action="store_true")
    args = p.parse_args()
    run(args.geometry, args.limit, args.correct, args.sheets, args.one, args.contrast)
