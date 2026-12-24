"""Fine-tune the novel-view code fusion using the accepted true-voxel objective."""

import argparse
import time

import numpy as np
import torch
from torch.nn import functional as F

from novel_view import OUT, SEED, arrays, load_parent, pipeline, TargetRows
from novel_view_fusion import Fusion, MODES, CAMERA_SET, generate, load_generator
from daytime_image_teacher import image_voxel_loss, image_render_loss


def fit(mode, steps, rate, resume):
    source, _, codes, ready = arrays()
    ids = np.flatnonzero(ready)
    rows = TargetRows()
    parent, record = load_parent()
    assert rows.digest == record["dataset_sha256"]
    generator = load_generator()
    digest = pipeline.training.digest(OUT / "generator.pt")
    model = Fusion(mode).cuda()
    if resume:
        saved = torch.load(
            OUT / f"fusion-{mode}.pt", weights_only=True, map_location="cpu"
        )
        assert saved["generator"] == digest
        model.load_state_dict(saved["state"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=rate * 0.1
    )
    rng = np.random.default_rng(SEED + 10)
    history = []
    started = time.time()
    for step in range(1, steps + 1):
        batch = rng.choice(ids, 4)
        raw = torch.from_numpy(source[batch]).cuda()
        target = torch.stack([rows.row(int(i)) for i in batch])
        bg = target.new_tensor(pipeline.BACKGROUND)
        matte = (raw == pipeline.quantize(bg)).all(-1, keepdim=True)
        clean = torch.where(matte, bg, raw.float() / 255)
        altered = clean
        if step % 2:
            if step % 4 == 1:
                texture = (bg + 0.1 * torch.randn_like(clean)).clamp(0, 1)
            else:
                colors = torch.rand((len(batch), 2, 3), device="cuda") * 0.75 + 0.1
                stripes = (torch.arange(64, device="cuda") // 8 % 2).long()
                texture = colors[:, stripes, None, :].expand_as(clean)
            altered = torch.where(matte, texture, clean)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            base = parent.image_code(altered).float()
            candidates = (
                None
                if mode == "control"
                else generate(generator, altered, CAMERA_SET, rgb=mode == "rgb")
            )
            if mode == "rgb":
                candidates = pipeline.quantize(candidates).float() / 255
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            code = model(base, candidates)
        objective = image_voxel_loss(
            parent,
            code,
            target,
            tversky_fp=0.5,
            symmetry_weight=0.35,
            orbit_weight=0.15,
            source=altered,
        )
        render = image_render_loss(parent, code, clean, step, feedback_source=altered)
        if render is not None:
            objective = objective + render
        # A mild latent-space prior retains the accepted decoder's code distribution.
        target_code = torch.from_numpy(codes[batch, 1]).cuda().float()
        objective = objective + 0.05 * F.mse_loss(code, target_code)
        objective.backward()
        optimizer.step()
        schedule.step()
        if step % 100 == 0 or step == steps:
            history.append(
                dict(step=step, loss=float(objective), seconds=time.time() - started)
            )
            print(mode, history[-1], flush=True)
        if step % 500 == 0 or step == steps:
            path = OUT / f"fusion-{mode}-direct.pt"
            pending = path.with_suffix(".pending")
            torch.save(
                dict(
                    state=model.state_dict(),
                    mode=mode,
                    steps=step,
                    generator=digest,
                    parent=record["checkpoint_sha256"],
                    history=history,
                    resume=resume,
                ),
                pending,
            )
            pending.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=MODES)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--rate", type=float, default=0.0003)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    fit(args.mode, args.steps, args.rate, args.resume)
