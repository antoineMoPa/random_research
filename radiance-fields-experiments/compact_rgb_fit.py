"""Fit sparse cell codes from RGB alone and compare against saved standard renders."""
import json
from html import escape
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from compact_cell_detail import load_cell_model
from compact_geometry import EXPERIMENT, publish_report_section
from compact_local_detail import DETAIL, embed_rows, geometry_models, native_projection, pipeline

STANDARD = EXPERIMENT / "stage-19-standard"
LABELS = ("Stage 19", "Local cells", "RGB fit")


def read_image(name):
    with Image.open(STANDARD / name) as image:
        return torch.tensor(np.array(image.convert("RGB")), device="cuda").flip(0)[None].float()/255


def detail(rgb):
    return rgb - F.avg_pool2d(rgb.movedim(-1,1), 5, 1, 2).movedim(1,-1)


def fit(network, base, common, initial, source):
    # Keep sparse support fixed. No ground truth or second view enters optimization.
    support = initial.abs().amax(1, keepdim=True) > 0
    delta = torch.zeros_like(initial, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=.14)
    for _ in range(24):
        optimizer.zero_grad(set_to_none=True)
        field = network.decode_cells(base, common, initial + delta * support)
        error = pipeline.render_field(field, *pipeline.ISO, side=64) - source
        loss = error.square().sum() + 2*detail(error).square().sum() + .001*delta.square().sum()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(-2,2)
    return network.decode_cells(base, common, initial + delta.detach()*support)


def run():
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    network = load_cell_model(DETAIL/"cells-image.pt").requires_grad_(False)
    samples = json.loads((STANDARD/"examples.json").read_text())
    rows, panels = [], []
    for i, sample in enumerate(samples):
        source = read_image(sample["file"])
        bg = source.new_tensor(pipeline.BACKGROUND)
        source = torch.where((pipeline.quantize(source)==pipeline.quantize(bg)).all(-1,keepdim=True), bg, source)
        with torch.no_grad():
            common = parent.image_code(source)
            base = parent.reconstruct(common, True, pipeline.ISO)
            cameras = (pipeline.ISO,)
            prior = mask.render(mask.from_parent_latent(common,parent), cameras)
            refined = network.refined_source_mask(base, source[:,None], cameras, prior)
            features = native_projection(base, source[:,None], cameras, mask=refined, source_weight=.45)
            projected = network.project_features(parent, base, features, common, pipeline.ISO, 0)
            code = network.encode_cells(base, projected, common)
            local = network.decode_cells(base, common, code)
        fitted = fit(network, base, common, code, source)
        images = []
        for j, camera in enumerate((pipeline.ISO, pipeline.NOVEL[0])):
            target = read_image(f"Target-{i}-{j}.webp")
            renders = [pipeline.render_field(field, *camera, side=128) for field in (base,local,fitted)]
            saved = read_image(f"Image-{i}-{j}.webp")
            if (saved-renders[0]).abs().mean() > .002:
                raise ValueError(f"Stage 19 mismatch at {i}, {j}")
            visible = (target-bg).abs().amax(-1) > .02
            for label, image in zip(LABELS,renders,strict=True):
                rows.append(dict(name=sample["name"], view=j, model=label,
                                 rgb=float((image-target).abs()[visible].mean()),
                                 texture=float(detail(image-target).abs()[visible].mean())))
            images.append([x[0] for x in [target,*renders]])
        panels.append(f'<h3>{escape(sample["name"])}</h3><img loading="lazy" style="width:100%;max-width:896px" alt="Target, Stage 19, local cells, RGB fit" src="{embed_rows(images)}">')
        print(i, sample["name"], flush=True)
    summary = []
    for j in range(2):
        for label in LABELS:
            selected = [row for row in rows if row["view"]==j and row["model"]==label]
            summary.append(dict(view=j, model=label, **{k:mean(r[k] for r in selected) for k in ("rgb","texture")}))
    print(summary)
    (DETAIL/"rgb-fit.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=2))
    body = f"""<h2>Single-image texture · {len(samples)} standard scenes</h2>
    <p>The original standard table below compares stages 18 and 19. Here the same 64×64 RGB inputs also go through
    the 63³ local encoder with zero extra views. RGB fit adjusts only the active cell codes for 24 steps
    through the frozen decoder and renderer using the input image alone. This adds encoding time.</p>
    <p>Errors against 128×128 voxel renders over target pixels differing from background by more than 0.02.
    Detail measures the absolute difference after subtracting a 5×5 average. Lower is better. The novel angle was excluded from fitting.</p>
    <table><tr><th>Camera</th><th>Decoder</th><th>RGB error</th><th>Detail error</th></tr>"""
    for entry in summary:
        body += f'<tr><td>{"Novel" if entry["view"] else "Input pose"}</td><td>{entry["model"]}</td><td>{entry["rgb"]:.5f}</td><td>{entry["texture"]:.5f}</td></tr>'
    verdict = ("Fitting worsened novel-view detail relative to both alternatives."
               if summary[5]["texture"] > max(row["texture"] for row in summary[3:5])
               else "Compare the novel-view errors before choosing a decoder.")
    body += f"""</table><p><b>{verdict}</b> The fit can alter both color and opacity. This is an experimental comparison only.</p><p>Left to right · voxel target, Stage 19, local cells, RGB fit. Top row shows the input pose, bottom row the novel pose.</p>"""
    publish_report_section("rgb-fit",body+"".join(panels[:2])+"<details><summary>Remaining scenes</summary>"+"".join(panels[2:])+"</details>", live=True)


if __name__ == "__main__":
    run()
