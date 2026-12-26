"""Texture refinement with 256px ray patches and surface supervision on all 12k original meshes."""

import hashlib
import time
import numpy as np
import torch
import torch.nn.functional as F
from . import SEED, WORK
from .scenes import BG, basis, hashes, NTRAIN, HOLDOUT
from .train import example, Model, frozen, publish, loss, loss_terms
from .refine import load_head
from .surface import preserve

STEPS = NTRAIN // 2


def sample_patch_grid(target, cam, rng):
    # Random foreground pixels are sampled proportional to alpha. Each local
    # patch spans a contiguous 10 x 10 region on the native 256px image.
    device = target.device
    rot = basis(target.new_tensor(cam))
    axis = torch.arange(10, device=device) - 4.5
    v, u = torch.meshgrid(axis, axis, indexing="ij")
    offsets = torch.stack([u, v], -1) * 2.16 / 256
    a = target[..., 3].reshape(-1)
    sampled = torch.searchsorted(
        a.cumsum(0), torch.rand(24, device=device, generator=rng) * a.sum()
    ).clamp_max(len(a) - 1)
    xyz = torch.stack([sampled // 16384, (sampled // 128) % 128, sampled % 128], -1).float() / 63.5 - 1
    centers = xyz @ rot[:2].T
    uv = centers[:, None, None, :] + offsets[None]
    z = (torch.arange(176, device=device) + 0.5) * (2.8 / 176) - 1.4
    grid = (uv @ rot[:2]).unsqueeze(-2) + z[:, None] * rot[2]
    return grid.flip(-1).reshape(1, 240, 10, 176, 3)


def render_patches(field, grid):
    alpha = field[..., 3:]
    premul = torch.cat([field[..., :3] * alpha, alpha], -1)
    val = F.grid_sample(premul.movedim(-1, 1), grid, align_corners=True).movedim(1, -1)
    a = val[..., 3].clamp(0, 1 - 1.0e-6)
    trans = (1 - a).cumprod(-1)
    weights = F.pad(trans[..., :-1], (1, 0), value=1.0)
    # Ray spacing here is 2.8/176, within 1.1% of the training voxel spacing.
    image = (val[..., :3] * weights[..., None]).sum(-2) + trans[..., -1:] * field.new_tensor(BG)
    return image.reshape(-1, 10, 10, 3).movedim(-1, 1), 1 - trans[..., -1].reshape(-1, 1, 10, 10)


def patch_loss(field, target, novel, rng):
    grid = sample_patch_grid(target, novel, rng)
    rgb, alpha = render_patches(field, grid)
    ref, mask = render_patches(target, grid)
    e = rgb - ref
    interior = -F.max_pool2d(-mask, 5, 1)
    texture = ((e[:, :, 2:-2, 2:-2] - F.avg_pool2d(e, 5, 1)).abs() * interior).mean()
    return 3 * e.abs().mean() + 2 * (alpha - mask).abs().mean() + 12 * texture


def run():
    torch.cuda.set_per_process_memory_fraction(0.52)
    torch.manual_seed(SEED + 1)
    keys = hashes()[HOLDOUT:]
    assert len(keys) == NTRAIN
    np.random.default_rng(SEED + 1).shuffle(keys)
    digest = hashlib.sha256("".join(keys).encode()).hexdigest()
    base = Model("cuda")
    head, prior = load_head(WORK / "atlas128.pt", "cuda")
    assert prior == 10000
    head.train().requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=0.00045)
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, 0.00045, total_steps=STEPS, pct_start=0.07)
    start = 0
    path = WORK / "texture.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["digest"] == digest
        head.load_state_dict(saved["state"])
        opt.load_state_dict(saved["optimizer"])
        lr.load_state_dict(saved["lr"])
        start = saved["step"]
    t0 = time.monotonic()
    values = []
    publish("Atlas-128 · 20,000 examples complete. Refining with 256px ray patches on 12,000 originals.")
    generator = torch.Generator(device="cuda")
    for step in range(start, STEPS):
        opt.zero_grad(set_to_none=True)
        for i in [2 * step, 2 * step + 1]:
            generator.manual_seed(SEED + i)
            rgb, cams, target, novel = example([keys[i]], i + 20000, "cuda")
            coarse, depths = frozen(base, rgb, cams)
            raw = head(coarse, rgb, cams, 24, depths)
            output = preserve(coarse, raw, len(cams) == 1)
            terms = loss_terms(output, target, novel)
            texture = patch_loss(output, target, novel, generator)
            # Encourage accurate surface occupancy measured at one coarse optical step.
            opacity = 1 - (1 - raw[..., 3]).square()
            hit = target[..., 3]
            coverage = 1 - 2 * (opacity * hit).sum() / (opacity.sum() + hit.sum()).clamp_min(1)
            total = 0.65 * loss(terms) + 1.6 * texture + 2.2 * coverage
            (total / 2).backward()
            values.append(torch.stack([total, texture, coverage]).detach())
            del raw, output, terms, target, total, texture, coverage, opacity
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        s = step + 1
        if s % 50 == 0 or s <= 5:
            avg = (time.monotonic() - t0) / (s - start)
            print(
                s,
                torch.stack(values).mean(0).tolist(),
                float(norm),
                round(avg, 3),
                round(torch.cuda.max_memory_reserved() / 1e9, 2),
                flush=True,
            )
            values = []
        if s % 250 == 0 or s == 10:
            torch.save(
                dict(
                    state=head.state_dict(),
                    optimizer=opt.state_dict(),
                    lr=lr.state_dict(),
                    step=s,
                    digest=digest,
                ),
                WORK / "texture.tmp",
            )
            (WORK / "texture.tmp").replace(path)
            msg = f"Atlas-128 · Full pass complete. Texture refinement · {s:,} of {STEPS:,} updates on {2*s:,} originals."
            publish(msg)
            print(msg, flush=True)


if __name__ == "__main__":
    run()
