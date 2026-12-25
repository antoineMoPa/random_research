"""One matched evaluation for the board. Run with --evaluate to refresh evidence."""

import argparse
import base64
import json
from datetime import datetime
from html import escape
from io import BytesIO
from statistics import mean

from compact_geometry import (
    EXPERIMENT,
    PARENT,
    ROOT,
    SEED,
    TASK,
    evaluation_examples,
    fresh_examples,
    held_out_examples,
    pipeline,
    shared_decoder_path,
    source_image,
    write_html,
)

DETAIL = ROOT / "detail"
RESULT = DETAIL / "current-model.json"
LATEST = EXPERIMENT.parent.parent / "latest.html"
ANGLES = ((180, 0), (270, 0), (45, 35), (225, -25))
ROUTES = ("1 image", "3 images", "Voxel grid")


def evaluate(projected=None, destination=RESULT):
    import torch
    from PIL import Image
    from compact_cell_detail import load_cell_model
    from precision.harmonics import encode
    from compact_local_detail import (
        NovelDetailHead,
        blend_novel_highpass,
        geometry_models,
        image_detail,
        pattern_field,
        render_rgba,
    )

    files = [PARENT, shared_decoder_path("mask"), DETAIL / "cells-image.pt", DETAIL / "refine-novel.pt"]
    from precision.benchmark import TEST, thin_mask
    from precision.infer import estimate
    from precision.projected import load_projected

    if projected is not None:
        files.append(projected)
    weights = {p.name: dict(size=p.stat().st_size, sha=pipeline.training.digest(p)) for p in files}
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(files[2])
    head = NovelDetailHead().cuda().eval()
    head.load_state_dict(torch.load(files[3], weights_only=True, map_location="cpu")["state"])
    assert parent.view_count == 6 and net.channels == 8 and net.separate_image_encoder
    decoder = load_projected(projected, weights[files[2].name]["sha"], "cuda") if projected else None
    rows, gallery = [], []

    def picture(rgb):
        stream = BytesIO()
        Image.fromarray(pipeline.quantize(rgb[0, ..., :3]).flip(0).cpu().numpy()).save(stream, format="PNG")
        return base64.b64encode(stream.getvalue()).decode()

    with torch.inference_mode():
        for group, size in (("held_out", 24), ("fresh", 8), ("striped", 8), ("checked", 8)):
            held = group == "held_out"
            examples = list(
                evaluation_examples(
                    "held_out" if held else "fresh", held_out_examples if held else fresh_examples
                )
            )
            assert len(examples) == size
            for i, (_, name, field, rgb) in enumerate(examples):
                target = field[None].cuda()
                if group in ("striped", "checked"):
                    check = group == "checked"
                    target = pattern_field(target, SEED + (950000 if check else 900000) + i, checker=check)
                    source = pipeline.render_field(target, *pipeline.ISO, side=64, alpha_aware=True)
                else:
                    source = source_image(target, rgb, "cuda")
                refs = [render_rgba(target, a) for a in TEST]
                flat = thin_mask(target)
                example = dict(name=name, group=group, poses=[])
                show = i in ((0, 1, 6) if held else (1,))
                for count, route in zip((1, 3, 0), ROUTES, strict=True):
                    cams = (pipeline.ISO, (0, 0), (90, 0)) if count == 3 else (pipeline.ISO,)
                    images = torch.stack(
                        [
                            (
                                source
                                if count
                                else pipeline.render_field(target, *pipeline.ISO, side=64, alpha_aware=True)
                            ),
                            *[pipeline.render_field(target, *a, side=64) for a in cams[1:]],
                        ],
                        1,
                    )
                    latent, base, _, result = encode(
                        parent, mask, net, images, cams, None if count else target
                    )
                    if decoder is not None and count:
                        result = estimate(parent, mask, net, decoder, images, cams)
                    direct = parent.novel_views(latent, TEST).unbind(1)
                    renders = [render_rgba(result, a) for a in TEST]
                    improved = [
                        blend_novel_highpass(v, head(v, r), 0.75 if count == 1 else 1.0)
                        for v, r in zip(direct, renders, strict=True)
                    ]
                    baseline = [render_rgba(base, a) for a in TEST]
                    record = dict(group=group, name=name, route=route)
                    for label, model, views in (
                        ("parent", base, baseline),
                        ("current", result, renders),
                        ("direct", None, improved),
                        ("old_direct", None, direct),
                    ):
                        scores = [
                            image_detail(v[..., :3], v[..., 3], t[..., :3], t[..., 3])
                            for v, t in zip(views, refs, strict=True)
                        ]
                        record[label] = dict(
                            rgb=mean(float(x[1]) for x in scores), detail=mean(float(x[3]) for x in scores)
                        )
                        if model is not None:
                            a, b = model[..., 3] >= 0.5, target[..., 3] >= 0.5
                            record[label]["flat"] = int(flat.sum())
                            record[label]["hits"] = int((a & flat).sum())
                            record[label]["iou"] = float((a & b).sum() / (a | b).sum().clamp_min(1))
                    rows.append(record)
                    if show:
                        example["poses"].append(
                            [
                                [picture(v) for v in (refs[k], baseline[k], renders[k], improved[k])]
                                for k in (4, 0, 6)
                            ]
                        )
                if show:
                    example["source"] = [picture(source)] + [
                        picture(pipeline.render_field(target, *a, side=64)) for a in ((0, 0), (90, 0))
                    ]
                    gallery.append(example)
                print(group, i, name, flush=True)
    assert all(pipeline.training.digest(p) == weights[p.name]["sha"] for p in files)
    write_html(
        destination,
        json.dumps(
            dict(
                rows=rows,
                gallery=gallery,
                weights=weights,
                angles=TEST,
                decoder=projected.stem if projected else None,
                angular=bool(decoder and decoder.angular),
                date=datetime.now().strftime("%d %b %Y · %H:%M"),
                lift=mask.lift_counts,
            ),
            allow_nan=False,
        ),
    )


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f3f5f6;color:#172b38;font:16px/1.48 system-ui,sans-serif}
main{max-width:1000px;margin:auto;padding:24px 16px}section,header{background:white;border:1px solid #dce3e7;
border-radius:16px;padding:clamp(14px,3vw,28px);margin-bottom:16px}header{background:#102937;color:#fff}
h1,h2,p{margin:0 0 10px}h1{font-size:clamp(25px,5vw,40px);line-height:1.15;letter-spacing:-.04em}
h2{font-size:22px}p:last-child{margin-bottom:0}small,.note{font-size:14px;color:#506470}
header small{color:#a9dbd7;display:block;margin-bottom:12px}
.stats,.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:14px 0}
.stats div,.steps div,aside{background:#eef5f4;padding:14px;border-radius:9px}
.stats strong{font-size:26px;display:block;color:#006859}aside{margin-top:14px}
.steps div{font-size:14px}.steps b{display:block;margin-bottom:6px;color:#02695d}
table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:10px 8px;white-space:nowrap;border-bottom:1px solid #dce3e7}
td:first-child,th:first-child{text-align:left}td b{color:#006859}th{font-weight:600}
.scroll{overflow:auto;margin-bottom:12px}summary{cursor:pointer;color:#056459;font-weight:600}
details{margin:12px 0}details[open] summary{margin-bottom:12px}
.panel{display:grid;grid-template-columns:repeat(5,1fr);gap:4px;align-items:center;text-align:center;font-size:14px}
.panel img,.inputs img{display:block;width:100%;border-radius:6px;background:#10111a}
.inputs{display:flex;align-items:center;gap:6px;margin:12px 0;flex-wrap:wrap}.inputs img{width:64px}
.panel .best{color:#006859}.panel .route{text-align:left}
select{font:inherit;padding:7px 10px;max-width:100%;border-radius:6px;color:inherit;border:1px solid #adbdc7;background:white}
.controls{display:flex;gap:10px;flex-wrap:wrap}
.stress{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr));gap:12px}
.stress div{min-width:0}.stress figure{margin:0}.stress img{display:block;width:100%}
.stress figure div{overflow:hidden;aspect-ratio:4/1}.stress small{display:block;margin-top:6px}
@media(max-width:640px){main{padding:8px}.steps{grid-template-columns:1fr}.stats div{padding:7px}
.stats strong{font-size:20px}.stats,.panel{font-size:12px;gap:3px}
.panel{grid-template-columns:repeat(4,1fr)}.panel .route{grid-column:1/-1}
.panel .blank{display:none}td,th{padding:7px 4px;font-size:13px}}
"""


def model_name(data):
    """Reserve the baseline name for its recorded weights."""
    recipe = json.loads((DETAIL.parent / "precision-recipe.json").read_text())
    if data.get("decoder") == "projected" and data["weights"] == recipe["model_files"]:
        return recipe["name"]
    return "Candidate"


def gallery(examples, expanded, label_3d):
    labels = {"held_out": "Held out", "fresh": "New shape", "striped": "Stripes", "checked": "Checks"}

    def img(data, alt):
        return f'<img alt="{escape(alt)}" src="data:image/png;base64,{data}">'

    options, panels = [], []
    angles = (
        ("Overhead · 72° elevation", "Side · 180° yaw", "Oblique · 315° yaw")
        if expanded
        else ("180°", "270°")
    )
    angle_options = "".join(f'<option value="{i}">{angle}</option>' for i, angle in enumerate(angles))
    for i, example in enumerate(examples):
        name = escape(example["name"])
        options.append(f'<option value="{i}">{name} · {labels[example["group"]]}</option>')
        inputs = "".join(img(v, f"Source {k+1}") for k, v in enumerate(example["source"]))
        for k, angle in enumerate(angles):
            panel = f"""<div class="scene" id="s{i}a{k}" {'hidden' if i or k else ''}>
            <div class="inputs">{inputs}<small>Input 1 alone or all three images</small></div>
            <div class="panel"><span class="blank"></span><b>Target</b><b>Stage 19</b>
            <b class="best">{label_3d}</b><b>Direct 2D</b>"""
            for route, poses in zip(ROUTES, example["poses"], strict=True):
                panel += f'<b class="route">{route}</b>'
                for label, data in zip(("Target", "Stage 19", label_3d, "Direct"), poses[k], strict=True):
                    panel += img(data, f'{label} · {example["name"]} · {route} · {angle}')
            panels.append(panel + "</div></div>")
    return f"""<section><h2>What survives a change of view?</h2>
    <p>Compare each row at the same camera angle. Try the jet to check the wings.</p>
    <div class="controls"><select aria-label="Object" id="object">{''.join(options)}</select>
    <select aria-label="View" id="angle">{angle_options}</select></div>
    {''.join(panels)}
    <p class="note">Stage 19 and {label_3d} are renders of reconstructed voxels. Direct 2D combines the current render with the view generator. The voxel row starts from the full target grid. Images are enlarged from 64 × 64.</p>
    <script>function showScene(){{const id='s'+document.getElementById('object').value+'a'+document.getElementById('angle').value;
    document.querySelectorAll('.scene').forEach(el=>el.hidden=el.id!==id)}}
    document.querySelectorAll('select').forEach(el=>el.onchange=showScene);showScene()</script></section>"""


def confirmation(data, label_3d):
    name = data.get("decoder")
    if not name:
        return ""
    path = DETAIL / "precision" / f"confirm-{name}.json"
    if not path.exists():
        return ""
    test = json.loads(path.read_text())
    if test["sha256"] != data["weights"][f"{name}.pt"]["sha"]:
        return ""
    rows = ""
    for count in (1, 3):
        summary = test["summary"][str(count)]

        def pair(metric, fmt):
            return " → ".join(format(summary[model][metric], fmt) for model in ("stage19", "selected"))

        rows += f'<tr><th>{count} {"image" if count==1 else "images"}</th><td>{pair("panel_recall",".1%")}</td><td>{pair("precision",".1%")}</td><td>{pair("iou",".1%")}</td><td>{pair("detail",".4f")}</td></tr>'
    results = test["pairs"]["stage19"]["3"]
    low, high = results["panel_recall"]["interval"]
    examples = ""
    for panel in test["panels"]:
        if panel["count"] != 3:
            continue
        family = panel["name"].split("-")[0]
        cases = [r["scores"] for r in test["rows"] if r["count"] == 3 and r["group"] == family]
        recalls = " → ".join(
            format(mean(r[key]["panel_recall"] for r in cases), ".1%") for key in ("stage19", "selected")
        )
        examples += f'<div><b>{escape(family.title())} · {recalls}</b>'
        for key, label in (("target", "Target"), ("stage19", "Stage 19"), ("selected", label_3d)):
            offset = 100 * panel["rows"].index(key) / len(panel["rows"])
            examples += f"""<figure><small>{label}</small><div><img alt="{escape(family)} · {label}"
                style="transform:translateY(-{offset}%)" src="{escape(panel["image"])}"></div></figure>"""
        examples += "</div>"
    return f"""<details><summary>Independent check · 24 thin objects</summary>
    <p>After model selection, we evaluated eight synthetic gliders, eight desks and eight screens at different source poses. Panel recall measures the share of known wing, tabletop or screen voxels recovered, averaged by object.</p>
    <p>Voxel precision checks how much of the predicted volume belongs to the object. Each pair shows Stage 19 → {label_3d}.</p>
    <div class="scroll"><table><tr><th>Input</th><th>Panel recall ↑</th><th>Voxel precision ↑</th><th>Voxel IoU ↑</th><th>Novel detail ↓</th></tr>{rows}</table></div>
    <p>From three images, detail error fell on {results["detail"]["negative"]} of 24 objects. The 95% bootstrap interval for the panel recall gain was {100*low:.1f} to {100*high:.1f} percentage points across these three object families. Single-image texture error showed no clear improvement.</p>
    <p class="note">Three input images · Mean panel recall per family, Stage 19 → {label_3d}. Four test views of the first object in each family appear below.</p>
    <div class="stress">{examples}</div></details>"""


def camera_note(data):
    path = DETAIL / "precision" / "ensemble-cameras-projected.json"
    if not path.exists() or data.get("decoder") != "projected":
        return ""
    trial = json.loads(path.read_text())
    if trial.get("sha256") != data["weights"]["projected.pt"]["sha"]:
        return ""
    results = trial["summary"]
    sensitivity = ""
    check = path.with_name("robustness.json")
    if check.is_file():
        record = json.loads(check.read_text())
        if record.get("sha256") == trial["sha256"]:
            scores = record["summary"]["3"]
            sensitivity = f"""<p><b>Camera accuracy matters.</b> With three inputs, errors of 5° in yaw and 3° in pitch reduced voxel IoU from {results["reference+2"]["iou"]:.1%} to {scores["pose"]["iou"]:.1%}. Stage 19 scored {scores["stage19-pose"]["iou"]:.1%} with the same errors. With correct poses and Gaussian pixel noise (σ = 5/255), the current model scored {scores["noise"]["iou"]:.1%}.</p>"""
    rows = ""
    for n in (2, 6, 12):
        observed, generated = (results[f"{source}+{n}"] for source in ("reference", "generated"))
        rows += f'<tr><th>+{n}</th><td>{observed["iou"]:.1%}</td><td>{generated["iou"]:.1%}</td><td>{observed["detail"]:.4f}</td><td>{generated["detail"]:.4f}</td></tr>'
    return f"""<details><summary>How many additional views help?</summary>
    <p>Starting from one image ({results["one"]["iou"]:.1%} voxel IoU), supply extra reference renders or model predictions at matching poses. Each pair uses the same 48 scenes and eight test cameras.</p>
    <div class="scroll"><table><tr><th>Extra inputs</th><th>Reference IoU ↑</th><th>Generated IoU ↑</th><th>Reference detail ↓</th><th>Generated detail ↓</th></tr>{rows}</table></div>
    <p>Two extra cameras use the standard front and side poses. Six form a low ring, and twelve add a second elevated ring. View counts and layouts change together. Feeding generated inputs back through the source encoder lowered shape accuracy at every tested count.</p>{sensitivity}</details>"""


def storage_note(data):
    path = DETAIL / "precision" / "ensemble-storage.json"
    if not path.exists() or data.get("decoder") != "projected":
        return ""
    record = json.loads(path.read_text())
    if record["weights"]["projected"] != data["weights"]["projected.pt"]["sha"]:
        return ""
    rows = ""
    for k, route in zip(("1", "3"), ROUTES[:2], strict=True):
        half, integer = (record["summary"][k][bits] for bits in ("16", "8"))
        rows += f'<tr><th>{route}</th><td>{half["bytes"]/1e6:.2f} MB</td><td>{integer["bytes"]/1e6:.2f} MB</td><td>{half["seconds"]:.2f} s</td></tr>'
    worst = 100 * record["changes"]["iou"]["max_abs"]
    return f"""<details><summary>Per-object storage and encoding time</summary>
    <p>Each archive holds codes for all eight orientations. Decoding uses the shared model weights and requires no source images.</p>
    <div class="scroll"><table><tr><th>Inputs</th><th>FP16</th><th>INT8 cells</th><th>FP16 encoding</th></tr>{rows}</table></div>
    <p class="note">48-scene means on {escape(record["device"])}. Encoding includes 3D reconstruction and copying codes to CPU, excluding model loading and file compression. Across 96 input sets, the largest absolute IoU change after INT8 quantization was {worst:.3f} percentage points.</p></details>"""


def publish(activity="", evidence=""):
    selected = DETAIL / "precision" / "selected.json"
    data = json.loads((selected if selected.is_file() else RESULT).read_text())
    rows = data["rows"]
    assert len(rows) == 144 and len(data["gallery"]) == 6
    size = sum(item["size"] for item in data["weights"].values()) / 1e6

    def score(route, key, metric):
        selected = [x[key][metric] for x in rows if x["route"] == route]
        assert len(selected) == 48
        return mean(selected)

    scores, direct, stats = "", "", ""
    for route in ROUTES:

        def change(metric, fmt=".4f", keys=("parent", "current")):
            old, new = [format(score(route, key, metric), fmt) for key in keys]
            return f"<td>{old} → <b>{new}</b></td>"

        scores += f"<tr><th>{route}</th>{change('iou','.2%')}{change('rgb')}{change('detail')}</tr>"
        direct += f"<tr><th>{route}</th>{change('rgb',keys=('old_direct','direct'))}{change('detail',keys=('old_direct','direct'))}</tr>"
        stats += f"<div>{route}<strong>{score(route,'current','iou'):.1%}</strong>voxel IoU</div>"
    expanded = len(data["angles"]) == 8
    configuration = escape(data.get("decoder") or "cells-image")
    label_3d = escape(model_name(data))
    heading = label_3d if data.get("decoder") else "Stage 19 + 63³ local cells"
    architecture = ""
    if data.get("decoder"):
        direction = (
            " Eight spherical-harmonic terms encode which directions observed each feature."
            if data["angular"]
            else ""
        )
        architecture = f"""<p><b>Image refinement</b> · Each input supplies a learned 8 × 64 × 64 feature plane. A 3D network combines the projected features with neighboring cell codes at 64³, 32³ and 16³.{direction}</p>
        <p><b>Eight passes with shared weights</b> · Rotate and mirror the coordinate frame, align the eight predictions and average colors by opacity. For one image, blend the average equally with the original prediction. Three images use a small opacity increase for partially occupied cells. Voxel input bypasses these passes.</p>"""
    flat_rows = ""
    if expanded:
        for route in ROUTES:

            def recall(key):
                examples = [x[key] for x in rows if x["route"] == route]
                return sum(x["hits"] for x in examples) / sum(x["flat"] for x in examples)

            flat_rows += (
                f"<tr><th>{route}</th><td>{recall('parent'):.1%}</td><td>{recall('current'):.1%}</td></tr>"
            )
        jet = [x for x in rows if x["name"] == "jet" and x["route"] != "Voxel grid"]
        jet_rows = "".join(
            f'<tr><th>{x["route"]}</th><td>{x["parent"]["hits"]:,} → {x["current"]["hits"]:,}</td>'
            f'<td>{x["parent"]["iou"]:.1%} → {x["current"]["iou"]:.1%}</td></tr>'
            for x in jet
        )
        jet_table = ""
        if jet:
            jet_table = f"""<p><b>Jet</b> · The target has {jet[0]["parent"]["flat"]:,} thin surface voxels. Counts and whole-object overlap show Stage 19 → {label_3d}.</p>
            <table><tr><th>Input</th><th>Thin voxels kept</th><th>Voxel IoU</th></tr>{jet_rows}</table>"""
        flat_rows = f"""<details><summary>Thin surfaces · how much survives?</summary>
        <table><tr><th>Input</th><th>Stage 19</th><th>{label_3d}</th></tr>{flat_rows}</table>
        <p>Recall across thin occupied target voxels. A flat patch has at least 15 of 25 sites occupied in one plane and at most two of five along its perpendicular axis. This test favors axis-aligned surfaces.</p>{jet_table}</details>"""

    def wins(route, metric):
        sign = 1 if metric == "iou" else -1
        return sum(
            sign * (x["current"][metric] - x["parent"][metric]) > 0 for x in rows if x["route"] == route
        )

    consistency = "".join(
        f"<tr><th>{r}</th><td>{wins(r,'iou')} / 48</td><td>{wins(r,'rgb')} / 48</td><td>{wins(r,'detail')} / 48</td></tr>"
        for r in ROUTES
    )
    angles = ", ".join(f"({a}, {b})" for a, b in data["angles"])
    viewer = "Viewer · Stage 19"
    if data.get("decoder") == "projected":
        viewer = '<a style="color:inherit" href="http://127.0.0.1:8765/model-viewer/">Open local viewer →</a> · Public viewer unchanged'
    intro = f"""<small>3D LATENTS &nbsp; / &nbsp; {data['date']} &nbsp; / &nbsp; {size:.1f} MB</small>
    <h1>{heading}</h1>
    <p>64³ output · 63³ cells · <b>Stage 19 + {configuration}.pt</b> &nbsp; / &nbsp; {viewer}</p>"""
    status = escape(activity or "Evaluation complete. No training in progress.")
    title = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">"""
    update = (
        title
        + f"""<title>{heading} · Update</title><style>
    body{{font:16px/1.5 system-ui;color:#173341;margin:24px auto;padding:0 18px;max-width:700px}}h1{{font-size:25px;margin:4px 0}}
    small,b{{color:#066f61}}.stats{{display:flex;gap:8px}}.stats div{{flex:1;background:#edf6f4;border-radius:8px;padding:10px;font-size:13px}}
    strong{{display:block;font-size:21px}}h2{{font-size:17px;margin-bottom:4px}}</style>{intro}
    <div class="stats">{stats}</div><p>Three posed inputs improve detail on {wins("3 images","detail")} of 48 scenes over Stage 19. Single-image texture remains blurry.</p>
    <h2>Experiment status</h2>{status}<p><small>See latest.html for images, architecture and the 48-scene comparison.</small></p></html>"""
    )
    weights = "".join(
        f"<tr><td>{name}</td><td>{item['size']/1e6:.3f}</td><td><code>{item['sha'][:12]}</code></td></tr>"
        for name, item in data["weights"].items()
    )
    scale = DETAIL / "precision" / "scale-section.html"
    if not evidence and data.get("decoder") == "projected" and scale.is_file():
        evidence = scale.read_text()
    scale_link = '<a href="#scale">View the 256px scale pilot ↓</a>' if 'id="scale"' in evidence else ""
    latest = (
        title
        + f"""<title>{heading} · Reconstruction report</title><style>{STYLE}</style><body><main>
    <header>{intro}</header>
    <section><h2>What the model can reconstruct</h2>
    <div class="stats">{stats}</div>
    <p>Three posed images reduce detail error on {wins("3 images","detail")} of 48 scenes compared with Stage 19. A single image still leaves blurred texture and duplicate edges. The voxel result measures reconstruction from a complete grid.</p>
    <aside><b>Experiment status</b> · {status} {scale_link}</aside></section>
    {gallery(data["gallery"],expanded,label_3d)}
    <section><h2>Reconstruction accuracy</h2><p>Stage 19 → <b>{label_3d}</b>. Higher overlap is better. Lower errors are better.</p>
    <div class="scroll"><table><tr><th>Input</th><th>Voxel IoU ↑</th><th>Novel RGB ↓</th><th>Novel detail ↓</th></tr>{scores}</table></div>
    <p class="note">Each scene counts once. The 48 cases include 24 held-out scenes, eight fresh shapes and striped and checked versions of those eight shapes. Scores cover {len(data["angles"])} cameras excluded from the image inputs. The two extra source images are independent renders of the reference object.</p>
    <details><summary>How often does the model beat Stage 19?</summary>
    <div class="scroll"><table><tr><th>Input</th><th>Shape</th><th>RGB</th><th>Detail</th></tr>{consistency}</table></div>
    <p class="note">Strict wins by scene. Related compositions and pattern variants share underlying objects.</p></details>
    {flat_rows}
    {confirmation(data, label_3d)}
    {camera_note(data)}
    <details><summary>Direct 2D output and measurement details</summary>
    <div class="scroll"><table><tr><th>Input</th><th>Novel RGB ↓</th><th>Novel detail ↓</th></tr>{direct}</table></div>
    <p>Direct Stage 19 outputs → refined direct outputs. Voxel IoU measures occupied volume at 0.5 opacity. RGB measures absolute foreground color error on a 0–1 scale. Detail measures the error after subtracting a 5 × 5 average inside the silhouette.</p>
    <p>Input yaw and pitch in degrees · (139, 35.26), plus (0, 0) and (90, 0) for three images. Test cameras · {angles}. Alpha-aware rendering uses 48 samples per ray.</p></details></section>
    <section><h2>How the model works</h2>
    <div class="steps"><div><b>01 · Encode the object</b>One or three posed 64² RGB images, or a 64³ RGBA grid, produce 2,048 global values and an 8³ spatial grid with 48 channels.</div>
    <div><b>02 · Build the coarse field</b>Stage 19 generates six orbit views. The decoder combines their RGB and latent features with the 26,624-value shared code.</div>
    <div><b>03 · Encode local detail</b>A silhouette estimate guides pixel projection. Separate RGB and voxel encoders store eight values per active cell in a sparse 63³ grid. No extra synthetic views enter this step.</div></div>
    <p><b>3D output</b> · The local decoder predicts corrections for each cell’s eight corners. Shared corners are averaged into a 64³ color and opacity field that can be rendered from any angle.</p>
    {architecture}
    <p><b>Direct 2D output</b> · A small network combines the rendered field and the original view prediction. This changes the image only.</p>
    {storage_note(data)}
    <details><summary>Model files and settings</summary><div class="scroll"><table><tr><th>File</th><th>MB</th><th>SHA-256 prefix</th></tr>{weights}</table></div>
    <p>FP16 shared and local codes. Full local opacity correction. The shared mask decoder supplies the single-image and voxel priors. Three images use the coarse field for visibility. The direct head uses 75% refined high frequencies for one image and 100% otherwise.</p></details></section>
    {evidence}</main></body></html>"""
    )
    write_html(LATEST, latest)
    write_html(TASK / "update.html", update)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--activity", default="")
    parser.add_argument("--projected", help="Local decoder checkpoint name without .pt")
    args = parser.parse_args()
    if args.evaluate:
        folder = DETAIL / "precision"
        if args.projected or (folder / "selected.json").exists():
            name = args.projected or json.loads((folder / "selected.json").read_text())["decoder"]
            evaluate(folder / f"{name}.pt", folder / "selected.json")
        else:
            evaluate()
    publish(args.activity)
