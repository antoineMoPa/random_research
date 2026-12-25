"""Residual fusion of aligned 3D reconstructions using spatial disagreement."""

import argparse
import json
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

from compact_cell_detail import load_cell_model
from precision.consensus import fuse
from precision.benchmark import RUN, TEST, cases, thin_mask, write_html, embed_rows
from compact_geometry import SEED, TrainingRows, save
from compact_local_detail import DETAIL, geometry_models, pattern_field, pipeline, render_rgba
from precision.report import publish
from precision.pose_ensemble import predict, combine
from precision.evaluate import loaded, measure, summarize
from precision.projected import losses
from precision.surface import block


class Agreement(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry = block(24, 16, 1)
        self.context = nn.Sequential(block(16, 24), block(24, 24), block(24, 16))
        self.exit = nn.Sequential(block(32, 16), nn.Conv3d(16, 4, 1))
        nn.init.zeros_(self.exit[-1].weight)
        nn.init.zeros_(self.exit[-1].bias)

    def forward(self, fields, count):
        anchor = fuse(fields, count, "anchor")
        full = combine(fields)
        stack = torch.stack(fields)
        alpha = stack[..., 3:]
        # Never treat arbitrary colors in empty voxels as supporting observations.
        weighted = torch.cat((stack[..., :3] * alpha, alpha), -1)
        std = weighted.std(0, unbiased=False)
        lowest = weighted.amin(0)
        highest = weighted.amax(0)
        flag = torch.full_like(full[..., :1], float(count > 1))
        features = torch.cat(
            (
                fields[0],
                anchor,
                full,
                std,
                lowest,
                highest[..., 3:],
                flag,
                alpha.mean(0).square(),
                (alpha > 0.5).float().mean(0),
            ),
            -1,
        )
        x = self.entry(features.movedim(-1, 1))
        y = self.context(F.avg_pool3d(x, 2))
        interpolated = F.interpolate(y, scale_factor=2, mode="trilinear", align_corners=False)
        correction = self.exit(torch.cat((x, interpolated), 1)).movedim(1, -1).float()
        rgb = (anchor[..., :3] + 0.25 * correction[..., :3].tanh()).clamp(0, 1)
        a = anchor[..., 3:]
        opacity = (torch.logit(a.clamp(1e-6, 1 - 1e-6)) + 2 * torch.tanh(correction[..., 3:] / 2)).sigmoid()
        return torch.cat((rgb, opacity), -1)


def train(steps, deadline):
    torch.manual_seed(SEED + 7)
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    decoder, _ = loaded(RUN / "projected.pt")
    model = Agreement().cuda().to(memory_format=torch.channels_last_3d)
    data = TrainingRows()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00055, fused=True)
    recipe = dict(
        steps=steps,
        seed=SEED + 7,
        dataset=data.fields.digest,
        initial=pipeline.training.digest(RUN / "projected.pt"),
        parameters=sum(x.numel() for x in model.parameters()),
    )
    write_html(RUN / "agreement-recipe.json", json.dumps(recipe, indent=2))
    avg = []
    started = time.time()
    last = 0
    for step in range(1, steps + 1):
        images, cams, target = data.batch(1, multiple=step % 2 == 0)
        if step % 5 == 1:
            target = pattern_field(target, SEED + 28000 + step, checker=step % 4 < 2)
            images = torch.stack(
                [pipeline.render_field(target, *cam, side=64, alpha_aware=True) for cam in cams], 1
            )
        with torch.no_grad():
            fields = predict(parent, mask, net, images, cams, decoder)
            anchor = fuse(fields, len(cams), "anchor")
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = 0.00005 + 0.0005 * (1 + math.cos(math.pi * step / steps)) / 2
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(fields, len(cams))
        camera = ((137 * step) % 360, (23 * step) % 121 - 60)
        other = ((97 * step + 155) % 360, (31 * step) % 127 - 63)
        loss = losses(pred, target, fields[0], anchor, camera) + losses(
            pred, target, fields[0], anchor, other
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        avg.append(float(loss))
        stop = time.time() >= deadline or step == steps
        if step == 1 or step % 100 == 0 or stop:
            info = dict(
                step=step, elapsed=round(time.time() - started, 1), loss=sum(avg) / len(avg), complete=stop
            )
            print(info, flush=True)
            avg = []
            save(model, RUN / "agreement.pt", recipe=recipe, **info)
            write_html(RUN / "agreement-status.json", json.dumps(info))
            if time.time() - last > 100 or stop:
                publish(
                    f"Learning to reconcile eight predictions · step {step:,}. "
                    + (
                        "Scoring unseen objects."
                        if stop
                        else "Checking for duplicate edges and missing surfaces."
                    )
                )
                last = time.time()
        if stop:
            break


@torch.inference_mode()
def evaluate():
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    decoder, _ = loaded(RUN / "projected.pt")
    model = Agreement().cuda().eval()
    saved = torch.load(RUN / "agreement.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state"])
    rows, panels = [], []
    for group, name, target, images, cams in cases():
        fields = predict(parent, mask, net, images, cams, decoder)
        anchor = fuse(fields, len(cams), "anchor")
        refined = model(fields, len(cams))
        modes = {"anchor": anchor, "half": anchor.lerp(refined, 0.5), "learned": refined}
        refs = [render_rgba(target, c) for c in TEST]
        thin = thin_mask(target)
        scores = {}
        views = [refs]
        for mode, field in modes.items():
            scores[mode], pred = measure(field, target, refs, thin)
            views.append(pred)
        if name in ("jet", "cathedral", "Seven-step colored staircase", "Open colored lattice"):
            panels.append(
                dict(
                    name=name,
                    count=len(cams),
                    group=group,
                    rows=["target", *modes],
                    image=embed_rows([[v[k][0, ..., :3] for k in (0, 1, 4, 6)] for v in views]),
                )
            )
        rows.append(dict(group=group, name=name, count=len(cams), scores=scores))
    summary = summarize(rows)
    write_html(
        RUN / "agreement-result.json",
        json.dumps(dict(step=saved["step"], rows=rows, summary=summary, panels=panels), allow_nan=False),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--deadline", type=int, required=True)
    args = parser.parse_args()
    train(args.steps, args.deadline)
    evaluate()
