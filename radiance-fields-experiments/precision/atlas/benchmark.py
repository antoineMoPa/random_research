"""Matched unseen mesh evaluation. Camera labels are used only for controls and scoring."""

import argparse
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from compact_local_detail import image_detail
from precision.benchmark import thin_mask
from precision.scale_data import SOURCE, UNSEEN, NOVEL, CAMERAS, prepare
from precision.scale_eval import picture, sample, batch, Model, estimate
from radiance_cycle.mesh import load_object, render_mesh
from radiance_cycle.core import render_field
from . import WORK, SEED
from .scenes import BG
from .pose import predict, load_pose
from .report import record, averages

FOLDER = Path("/tmp/scaleup-256-128")
GROUPS = ("Single image", "Shuffled trio", "Irregular four")
PROTOCOL = """Each object has two withheld 256px mesh renders. RGB is mean absolute error on the foreground.
Detail is the error in the 5px high-pass residual on the interior. Silhouette is intersection over union.
Thin recall measures reconstructed flat patches. Surface F1 allows one 64³ cell of tolerance, after max pooling 128³ to 64³.
Known uses supplied cameras. RGB uses the same estimated cameras across methods. For scoring only, we align global yaw to one source.
An incorrect relative pose or elevation still counts as an error. These seven meshes are a development panel reused for model selection."""


def cases():
    if not all((FOLDER / (name + ".npz")).exists() for name in UNSEEN):
        prepare(FOLDER)
    rng = np.random.default_rng(SEED)
    for name in UNSEEN:
        data = sample(FOLDER / (name + ".npz"))
        low = batch(FOLDER, name, 64, 1, "cuda")[1]
        views = data["views"][3:].cuda().float()
        for group in GROUPS:
            if group == GROUPS[2]:
                path = WORK / (name + "-irregular.npz")
                angles = rng.uniform([0, -30], [360, 55], (4, 2)).tolist()
                if not path.exists():
                    obj = load_object(dict(name=name, path=SOURCE / (name + ".glb"), upright=None))
                    inputs = np.stack([render_mesh(obj, *cam, 256) for cam in angles])
                    rgb = inputs[..., :3] * inputs[..., 3:] + np.array(BG) * (1 - inputs[..., 3:])
                    np.savez_compressed(path, rgb=rgb.astype("f"), angles=angles)
                with np.load(path) as saved:
                    angles = saved["angles"].tolist()
                    rgb = torch.tensor(saved["rgb"], device="cuda")
            else:
                order = [0] if group == GROUPS[0] else rng.permutation(3).tolist()
                angles = [CAMERAS[i] for i in order]
                rgb = data["views"][order, ..., :3].cuda().float()
            yield name, group, rgb, angles, low, views


def controls(model, rgb, cams):
    small = F.avg_pool2d(rgb.movedim(-1, 1), 4).movedim(1, -1)[None]
    code = model.parent.encode_images(small, cams).half().float()
    stage = model.parent.reconstruct(code, True, cams[0])
    atlas = estimate(model.parent, model.mask, model.net, model.decoder, small, cams)
    return stage, atlas


def align(a, deg):
    if abs(deg) < 1.0e-6:
        return a
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    affine = a.new_tensor([[[c, 0, -s, 0], [0, 1, 0, 0], [s, 0, c, 0]]])
    inp = a[:, None]
    grid = F.affine_grid(affine, inp.shape, align_corners=True)
    return F.grid_sample(inp, grid, align_corners=True)[:, 0]


def shape_metrics(field, truth, thin, delta):
    opacity = field[..., 3]
    if opacity.shape[-1] == 128:
        opacity = F.max_pool3d(opacity[:, None], 2)[:, 0]
    pred = align(opacity, delta) >= 0.5

    def dilate(mask):
        return F.max_pool3d(mask[:, None].float(), 3, 1, 1)[:, 0] > 0

    def hit(a, b):
        return (a & b).sum() / b.sum().clamp_min(1)

    near = dilate(pred)
    p, r = hit(dilate(truth), pred), hit(near, truth)
    return dict(thin=float(hit(near, thin)), surface=float(2 * p * r / (p + r).clamp_min(1e-8)))


def native_metrics(field, truth, thin, delta):
    # Compare on the 128³ mesh lattice. Preserve the original optical spacing
    # of each model when applying the one-half occupancy threshold.
    opacity = field[..., 3]
    if opacity.shape[-1] == 64:
        opacity = F.interpolate(opacity[:, None], size=(128,) * 3, mode="trilinear", align_corners=True)[:, 0]
    else:
        opacity = 1 - (1 - opacity).pow(127 / 63)
    found = align(opacity, delta) >= 0.5
    near = F.max_pool3d(found[:, None].float(), 3, 1, 1)[:, 0] > 0
    actual = F.max_pool3d(truth[:, None].float(), 3, 1, 1)[:, 0] > 0
    p = (actual & found).sum() / found.sum().clamp_min(1)
    r = (near & truth).sum() / truth.sum().clamp_min(1)
    return dict(
        native_f1=float(2 * p * r / (p + r).clamp_min(1e-8)),
        native_thin=float((thin & near).sum() / thin.sum().clamp_min(1)),
        native_iou=float((truth & found).sum() / (truth | found).sum().clamp_min(1)),
    )


def score(field, views, truth, thin, delta, save):
    stats = shape_metrics(field, truth, thin, delta)
    images = []
    scores = []
    for (yaw, pitch), target in zip(NOVEL, views, strict=True):
        rgb, mask = render_field(
            field, yaw + delta, pitch, side=256, steps=128, alpha_aware=True, return_alpha=True
        )
        _, color, _, detail = image_detail(rgb, mask, target[None, ..., :3], target[None, ..., 3])
        a, b = mask[0] >= 0.5, target[..., 3] >= 0.5
        scores.append([float(color), float(detail), float((a & b).sum() / (a | b).sum().clamp_min(1))])
        if save:
            images.append(picture(rgb))
    stats.update(zip(["rgb", "detail", "silhouette"], np.mean(scores, 0).tolist()))
    return stats, images


def errors(cams, ordered):
    delta = cams[0][0] - ordered[0][0]
    yaw = [abs((p[0] - t[0] - delta + 180) % 360 - 180) for p, t in zip(cams, ordered)]
    pitch = [abs(p[1] - t[1]) for p, t in zip(cams, ordered)]
    return delta, float(np.mean(yaw[1:])) if yaw[1:] else 0.0, float(np.mean(pitch))


@torch.inference_mode()
def evaluate(args):
    if args.byte_inputs:
        import os

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.51)
    model = Model("cuda")
    net = load_pose(path=WORK / args.pose) if args.pose else None
    if args.ensemble:
        from .pose import Ensemble

        net = Ensemble(net, load_pose(path=WORK / "adapt.pt"))
    if args.one:
        from .correction import load_correction

        one, step = load_correction(args.one)
        args.title += f" · {step:,} single-view updates"
    if args.hybrid:
        from .hybrid import load_hybrid

        hybrid, hstep = load_hybrid(args.hybrid)
        args.title += f" · {hstep:,} updates"
    if args.correction:
        from .correction import load_correction

        correct, cstep = load_correction(args.correction)
        args.title += f" · {cstep:,} correction updates"
    if args.appearance:
        from .appearance import load_appearance

        if not args.hybrid:
            raise ValueError("Select the geometry checkpoint")
        paint, astep = load_appearance(args.appearance, geometry=args.hybrid)
        args.title += f" · {astep:,} color updates"
    if args.depth:
        from .depth import load_depth, shell

        depth_net = load_depth()
    if args.direct:
        from .direct import load_direct

        direct, dstep = load_direct(WORK / args.direct)
        args.title += f" · {dstep:,} direct updates"
    if args.head:
        from .refine import load_head

        if not net:
            raise ValueError("The 128³ evaluation requires RGB camera estimation")
        head, step = load_head(WORK / args.head, "cuda")
        args.title += f" · {step:,} updates"
        print(args.title, flush=True)
    start = time.monotonic()
    rows = []
    panel = cases()
    if args.split in ("unseen", "trained"):
        from .gap import comparison_cases

        panel = comparison_cases(args.split)
    elif args.split:
        from .holdout import cases as independent

        panel = independent(args.split)
    if args.joint and not args.normalize:
        raise ValueError("Select a framing mode with --joint")
    if args.normalize:
        from .framing import normalize, load_framing, plain_background

        framing = load_framing("cuda")
    for index, (name, group, rgb, angles, low, views) in enumerate(panel):
        if args.take:
            if len(angles) < 6:
                continue
            if args.subset:
                shuffle = (
                    np.random.default_rng(SEED + index + args.subset * 1000).permutation(len(angles)).tolist()
                )
                rgb = rgb[shuffle]
                angles = [angles[k] for k in shuffle]
            angles = angles[: args.take]
            rgb = rgb[: args.take]
            group = f"{args.take} input" + ("s" if args.take > 1 else "")
        if args.single:
            if args.split == "unseen" and len(rgb) > 1:
                continue
            rgb = rgb[:1]
            angles = angles[:1]
            group = "Standard single" if args.split == "unseen" else "Arbitrary single"
        if args.crops:
            from .framing import shifted

            rgb = shifted(rgb, index)
        if args.byte_inputs:
            rgb = ((rgb * 255).round().byte().cpu().float() / 255).to(rgb.device)
            bg = rgb.new_tensor(BG)
            rgb = torch.where(((rgb - bg).abs() < 0.5 / 255).all(-1, keepdim=True), bg, rgb)
            from .pose import ordered as image_order

            sequence = image_order(rgb)
            angles = [angles[j] for j in sequence]
            rgb = rgb[sequence]
        if args.normalize:
            before = plain_background(rgb)
            rgb = normalize(framing, rgb, args.normalize) if len(rgb) > 1 else plain_background(rgb)
        truth, thin = low[..., 3] >= 0.5, thin_mask(low)
        if args.split:
            from .reference import target

            mask128 = target(name, low.device)
            target128 = mask128.bool()
            thin128 = thin_mask(mask128[..., None].expand(-1, -1, -1, -1, 4))
        else:
            high = batch(FOLDER, name, 128, 1, "cuda")[1]
            target128, thin128 = high[..., 3] >= 0.5, thin_mask(high)
            del high
        row = dict(name=name, group=group, scores={})
        show = (name in ("jet", "tram", "cathedral") and group == GROUPS[1]) or (
            name == "lift-chair" and group == GROUPS[2]
        )
        if args.split == "test" and index < 6 and not args.take and not args.crops:
            import json
            from .holdout import FOLDER as heldout

            with np.load(heldout / f"{index+12:02}.npz") as item:
                meta = json.loads(item["meta"].item())
            row["author"] = meta["objaverse"]["author"]
            row["url"] = meta["trellis"]["file_identifier"]
            row["display"] = meta["name"]
            show = True
        if show:
            row["images"] = {"Input": picture(rgb[:1]), "Reference": picture(views[:1])}

        def measure(label, field, delta=0):
            scores, images = score(field, views, truth, thin, delta, show)
            scores.update(native_metrics(field, target128, thin128, delta))
            row["scores"][label] = scores
            if show:
                row["images"][label] = images[0]

        # The legacy generator uses the anchor to orient its auxiliary decoder.
        order = sorted(range(len(angles)), key=lambda k: -angles[k][1])
        known = [angles[k] for k in order]
        stage, atlas = controls(model, rgb[order], known)
        measure("Stage 19 known", stage)
        measure("Atlas-64 known", atlas)
        if net:
            if args.prior and len(rgb) == 1:
                from .inclination import camera_prior

                ids, cams = [0], camera_prior(net, rgb)
                selected = rgb
            elif args.inclination and len(rgb) == 1:
                from .inclination import predict_one

                ids, cams = [0], predict_one(net, rgb)
                selected = rgb
            elif args.joint:
                from .alignment import refine_collection

                ids, cams, selected = refine_collection(net, rgb, not torch.equal(before, rgb))
            elif args.align:
                from .alignment import aligned

                ids, cams = aligned(net, rgb)
            elif args.register:
                from .register import register

                ids, cams = register(net, rgb)
            else:
                ids, cams = predict(net, rgb)
            if not args.joint:
                selected = rgb[ids]
            ordered = [angles[k] for k in ids]
            delta, row["yaw"], row["pitch"] = errors(cams, ordered)
            row["poses"] = cams
            row["target"] = ordered
            if args.joint or order != ids or known != cams:
                stage, atlas = controls(model, selected, cams)
            measure("Stage 19 RGB", stage, delta)
            measure("Atlas-64 RGB", atlas, delta)
            if args.head:
                fine = head(atlas, selected, cams)
                measure("Atlas-128 RGB", fine, delta)
                if args.sharpen:
                    from .surface import sharpen

                    measure("Atlas-128 concentrated", sharpen(fine), delta)
                if args.preserve:
                    from .surface import preserve

                    anchored = preserve(atlas, fine, len(cams) == 1)
                    measure("Atlas-128 anchored", anchored, delta)
                    if args.carve:
                        from .surface import carve

                        measure("Atlas-128 masked", carve(anchored, selected, cams), delta)
                    del anchored
                del fine
            if args.direct:
                candidate = direct(selected, cams)
                measure("Direct 128", candidate, delta)
                del candidate
            if args.hybrid:
                from .surface import preserve

                fused = hybrid(atlas, selected, cams)
                measure("Depth fusion", fused, delta)
                anchored = preserve(atlas, fused, len(cams) == 1)
                measure("Fusion anchored", anchored, delta)
                if args.correction:
                    original = anchored
                    anchored = correct(anchored, selected, cams)
                    measure("Learned correction", anchored, delta)
                    if args.blend:
                        from .correction import blend_prior

                        anchored = blend_prior(original, anchored, cams)
                        measure("Blended surfaces", anchored, delta)
                    del original
                    if args.retain:
                        anchored = preserve(atlas, anchored, False)
                        measure("Retained surfaces", anchored, delta)
                if args.prior and len(cams) == 1:
                    from .inclination import single_prediction

                    anchored = single_prediction(one, atlas, fused, selected, cams)
                elif args.one and len(cams) == 1:
                    enhanced = one(fused, selected, cams)
                    measure("Single prior", enhanced, delta)
                    anchored = preserve(atlas, enhanced, False)
                    measure("Single retained", anchored, delta)
                if args.appearance:
                    painted = paint(anchored, selected, cams)
                    assert torch.equal(painted[..., 3], anchored[..., 3])
                    measure("Learned colors", painted, delta)
                if args.fit:
                    from .fit import fit

                    candidate = fit(
                        painted if args.appearance else anchored,
                        selected,
                        cams,
                        args.fit,
                        args.color_only,
                        args.smooth,
                    )
                    measure("Source fit", candidate, delta)
                    del candidate
                if args.appearance:
                    del painted
                if args.reproject:
                    from .reproject import reproject

                    measure("Source residuals", reproject(anchored, selected, cams), delta)
                del anchored
                del fused
            if args.depth:
                measure("Depth shell", shell(depth_net, selected, cams), delta)
        rows.append(row)
        print(
            name,
            group,
            round(time.monotonic() - start, 1),
            [round(s["rgb"], 4) for s in row["scores"].values()],
            flush=True,
        )
    for group in dict.fromkeys(r["group"] for r in rows):
        print(group, averages([r for r in rows if r["group"] == group]))
    result = dict(
        rows=rows,
        tag=args.name,
        best="Atlas-64",
        title=args.title,
        note=args.note,
        protocol=PROTOCOL,
        architecture=args.architecture,
    )
    if args.split:
        result["protocol"] = (
            PROTOCOL.split("These seven")[0]
            + "The independent panel contains previously withheld TRELLIS models."
        )
        if args.split == "trained":
            result["protocol"] = (
                PROTOCOL.split("These seven")[0]
                + "These 24 objects appeared in the first Atlas training pool."
            )
        result["split"] = args.split
    record(result, args.status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="controls")
    parser.add_argument("--pose")
    parser.add_argument("--split", choices=["validation", "unseen", "trained", "test"])
    parser.add_argument("--crops", action="store_true")
    parser.add_argument("--normalize", choices=["auto", "box", "learned", "selective"])
    parser.add_argument("--smooth", action="store_true")
    parser.add_argument("--fit", type=int)
    parser.add_argument("--color-only", action="store_true")
    parser.add_argument("--byte-inputs", action="store_true")
    parser.add_argument("--take", type=int, choices=(1, 2, 3, 4, 6))
    parser.add_argument("--subset", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--one")
    parser.add_argument("--prior", action="store_true")
    parser.add_argument("--ensemble", action="store_true")
    parser.add_argument("--inclination", action="store_true")
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--align", action="store_true")
    parser.add_argument("--reproject", action="store_true")
    parser.add_argument("--hybrid")
    parser.add_argument("--appearance")
    parser.add_argument("--correction")
    parser.add_argument("--blend", action="store_true")
    parser.add_argument("--retain", action="store_true")
    parser.add_argument("--depth", action="store_true")
    parser.add_argument("--direct")
    parser.add_argument("--head")
    parser.add_argument("--sharpen", action="store_true")
    parser.add_argument("--preserve", action="store_true")
    parser.add_argument("--carve", action="store_true")
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--title", default="Frozen comparison")
    parser.add_argument(
        "--note", default="Seven meshes, three input layouts and two withheld views per mesh."
    )
    parser.add_argument(
        "--architecture", default="Reference scores use known camera angles. RGB models receive only pixels."
    )
    parser.add_argument("--status", default="Evaluation complete.")
    args = parser.parse_args()
    if args.prior and not args.one:
        parser.error("--prior requires --one")
    if (args.correction or args.one or args.fit or args.appearance) and not args.hybrid:
        parser.error("Choose --hybrid for volume refinements")
    if (args.hybrid or args.joint or args.ensemble) and not args.pose:
        parser.error("Choose --pose for RGB camera inference")
    evaluate(args)
