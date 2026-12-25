"""Evaluate the scale pilots on unseen meshes, with the same 256px test renders."""

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
from statistics import mean

from PIL import Image
import torch
from compact_local_detail import image_detail
from compact_geometry import depth_target
from precision.infer import estimate
from precision.report import publish
from precision.scaleup import batch, Detail, frozen, resize_field, sample, Model, RUN, write_html
from precision.scale_data import CAMERAS, NOVEL, UNSEEN
from radiance_cycle.core import render_field

ORDER = ("Single pass", "Viewer", "64 → 64³", "256 → 64³", "64 → 128³", "256 → 128³", "Viewer + 128³")


def load(name, side, res, device="cuda"):
    state = torch.load(RUN / f"{name}-scale-{res}-{side}.pt", map_location="cpu", weights_only=True)
    head = Detail()
    head.load_state_dict(state["state"])
    return head.to(device).eval(), state["info"]


def picture(rgb):
    buf = BytesIO()
    im = (rgb[0, ..., :3].flip(0).clamp(0, 1) * 255).round().byte().cpu().numpy()
    Image.fromarray(im).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def result(field, target, views, save):
    truth = target[..., 3] >= 0.5
    found = field[..., 3] >= 0.5
    iou = float((truth & found).sum() / (truth | found).sum().clamp_min(1))
    scores = []
    images = []
    for angle, t in zip(NOVEL, views, strict=True):
        rgb, alpha = render_field(
            field, *angle, side=256, steps=128, alpha_aware=True, return_alpha=True
        )
        _, color, _, detail = image_detail(rgb, alpha, t[None, ..., :3], t[None, ..., 3])
        a, b = alpha[0] >= 0.5, t[..., 3] >= 0.5
        scores.append((float(color), float(detail), float((a & b).sum() / (a | b).sum().clamp_min(1))))
        if save:
            images.append(picture(rgb))
    return dict(
        rgb=mean(x[0] for x in scores),
        detail=mean(x[1] for x in scores),
        native_iou=iou,
        silhouette=mean(x[2] for x in scores),
        images=images,
    )


@torch.inference_mode()
def evaluate(args):
    torch.cuda.set_per_process_memory_fraction(0.55)
    publish("Scale comparison · Rendering seven held-out meshes at 256px from two new camera angles.")
    model = Model("cuda")
    heads = {f"{res} → {side}³": load(args.name, side, res) for side in (64, 128) for res in (64, 256)}
    records = []
    for name in UNSEEN:
        for count in (1, 3):
            cams = CAMERAS[:count]
            rgb, target = batch(args.folder, name, 128, count, "cuda")
            views = sample(args.folder / f"{name}.npz")["views"][3:].cuda().float()
            base, depths = frozen(model, rgb, cams)
            small = torch.nn.functional.avg_pool2d(rgb.movedim(-1, 1), 4).movedim(1, -1)[None]
            viewer = estimate(model.parent, model.mask, model.net, model.decoder, small, cams)
            fields = {"Single pass": base, "Viewer": viewer}
            for label, (head, info) in heads.items():
                planes = head.planes(rgb, info["res"])
                fields[label] = head(
                    resize_field(base, info["side"]), planes, depths, cams, info["tile"]
                )
            head, info = heads["256 → 128³"]
            viewer_depth = torch.stack([depth_target(viewer, c)[0] for c in cams]).movedim(-1, 1)
            fields["Viewer + 128³"] = head(
                resize_field(viewer, 128), head.planes(rgb, 256), viewer_depth, cams, info["tile"]
            )
            save = name in ("jet", "cathedral", "tram") and count == 3
            low = batch(args.folder, name, 64, count, "cuda")[1]
            scores = {
                k: result(v, target if v.shape[1] == 128 else low, views, save)
                for k, v in fields.items()
            }
            records.append(
                dict(
                    name=name,
                    count=count,
                    scores=scores,
                    ref=[picture(x[None]) for x in views] if save else [],
                )
            )
            print(name, count, [round(s["rgb"], 4) for s in scores.values()], flush=True)
    summary = {}
    for count in (1, 3):
        summary[str(count)] = {}
        for label in ORDER:
            rows = [r["scores"][label] for r in records if r["count"] == count]
            summary[str(count)][label] = {
                k: mean(v[k] for v in rows) for k in ("rgb", "detail", "native_iou", "silhouette")
            }
    report = dict(summary=summary, timings={k: v[1] for k, v in heads.items()}, records=records)
    write_html(RUN / f"{args.name}-scale-eval.json", json.dumps(report, allow_nan=False))
    print(summary, flush=True)
    report_html = section(report)
    write_html(RUN / "scale-section.html", report_html)
    publish("Scale pilots complete · See the 256px and 128³ comparison in latest.html.", report_html)


def section(data):
    rows = ""
    timings = data["timings"]
    for label in data["summary"]["1"]:
        metrics = ""
        for count in ("1", "3"):
            m = data["summary"][count][label]
            metrics += f'<td>{m["rgb"]:.4f}</td><td>{m["detail"]:.4f}</td><td>{m["silhouette"]:.1%}</td><td>{m["native_iou"]:.2%}</td>'
        display = label.replace("Viewer", "Atlas-64")
        rows += f"<tr><th>{display}</th>{metrics}</tr>"
    estimates = ""
    for label, t in timings.items():
        estimates += f'<tr><th>{label}</th><td>{1000*t["step_s"]:.0f} ms</td><td>{t["peak_gb"]:.2f} GB</td><td>{t["step_s"]*300:.0f} min</td></tr>'
    gallery = ""
    for record in data["records"]:
        if not record["ref"]:
            continue
        panels = ""
        labels = ["Target", "Viewer", "256 → 64³", "256 → 128³"]
        if "Viewer + 128³" in record["scores"]:
            labels.append("Viewer + 128³")
        for label in labels:
            images = record["ref"] if label == "Target" else record["scores"][label]["images"]
            panels += (
                f"<div><b>{label.replace('Viewer', 'Atlas-64')}</b>"
                + "".join(
                    f'<img src="data:image/png;base64,{img}" alt="{label} at {a}" style="display:block;width:100%;margin:4px 0">'
                    for img, a in zip(images, NOVEL)
                )
                + "</div>"
            )
        gallery += f'<details {"open" if record["name"]=="jet" else ""}><summary>{record["name"].title()} · three inputs</summary><div style="display:grid;grid-template-columns:repeat({len(labels)},minmax(148px,1fr));gap:4px;font-size:13px;overflow:auto">{panels}</div></details>'
    info = next(iter(timings.values()))
    change = ""
    initial = RUN / "pilot-scale-eval.json"
    if info.get("occupancy") and initial.exists():
        before = json.loads(initial.read_text())["summary"]["3"]["256 → 128³"]
        after = data["summary"]["3"]["256 → 128³"]
        change = f"""<p>With three images at 256px, adding an explicit occupancy loss changed 128³ voxel IoU from {before['native_iou']:.2%} to {after['native_iou']:.2%}. Novel detail error changed from {before['detail']:.5f} to {after['detail']:.5f}.</p>"""
    if "Viewer + 128³" in data["summary"]["3"]:
        three = data["summary"]["3"]
        old, new = three["Viewer"], three["Viewer + 128³"]
        wins = sum(
            r["scores"]["Viewer + 128³"]["rgb"] < r["scores"]["Viewer"]["rgb"]
            for r in data["records"]
            if r["count"] == 3
        )
        change += f"""<p><b>Across three-source cases</b> · Adding the 128³ head to the viewer reduced mean RGB error by {1-new["rgb"]/old["rgb"]:.1%}, improving {wins} of seven objects. Silhouette overlap moved from {old["silhouette"]:.1%} to {new["silhouette"]:.1%}. The viewer remains unchanged.</p>"""
    return f"""<section id="scale"><h2>Scale pilot · 256px and 128³</h2>
    <p>Separate from the selected model above. Native mesh renders feed a local CNN. Its projected features correct a single frozen 64³ prediction in overlapping 3D slices. All four heads trained for {info['steps']} steps each on 19 objects. Atlas-64 uses eight aligned passes. The last row applies the 256px head to that ensemble at inference.</p>{change}
    {gallery}
    <p class="note">Seven held-out meshes · two unseen 256px views each. Lower foreground RGB and interior detail errors are better. Mask IoU compares silhouettes on identical 256px renders. Voxel IoU uses the native sampled shell at each resolution. Compare voxel scores only within a grid size. Both use 0.5 opacity. These numbers use a different benchmark from the 48-scene table.</p>
    <div class="scroll"><table><tr><th>Pixels → grid</th><th colspan="4">One source</th><th colspan="4">Three sources</th></tr><tr><th></th>{'<th>RGB ↓</th><th>Detail ↓</th><th>Mask IoU ↑</th><th>Voxel IoU ↑</th>'*2}</tr>{rows}</table></div>
    <details><summary>Measured training time · {info['gpu']}</summary><div class="scroll"><table><tr><th>Pixels → grid</th><th>Per step</th><th>Reserved</th><th>18k estimate</th></tr>{estimates}</table></div>
    <p>Batch one, alternating one and three inputs, all output vertices supervised. Excludes mesh preparation, evaluation and the first four warm-up steps. Estimates assume the same cadence and loss.</p></details></section>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--name", default="pilot")
    evaluate(p.parse_args())
