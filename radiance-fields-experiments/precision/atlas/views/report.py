"""Visual evidence and separate image and 3D scores for single-photo trials."""

import json
from html import escape
from statistics import mean
from . import ROOT


def average(rows, key, method, metric):
    return mean(row[key][method][metric] for row in rows)


def table(rows, key, methods=None):
    metrics = [("rgb", "RGB error ↓"), ("detail", "Detail error ↓"), ("silhouette", "Silhouette ↑")]
    if key == "fields":
        metrics.extend(
            [("native_iou", "Voxel IoU ↑"), ("native_f1", "F1 ↑"), ("native_thin", "Thin recall ↑")]
        )
    html = (
        '<div class="scroll"><table><tr><th>Method</th>'
        + "".join(f"<th>{title}</th>" for _, title in metrics)
        + "</tr>"
    )
    for method in methods or rows[0][key]:
        html += f"<tr><td>{escape(method)}</td>"
        for k, _ in metrics:
            value = average(rows, key, method, k)
            html += f"<td>{value:.4f}</td>" if k in ("rgb", "detail") else f"<td>{value:.1%}</td>"
        html += "</tr>"
    return html + "</table></div>"


def gallery(images):
    text = f'<div class="scroll"><div class="gallery" style="--columns:{len(images)};min-width:{len(images)*138}px">'
    for name, value in images:
        text += f'<figure><figcaption>{escape(name)}</figcaption><img loading="lazy" alt="{escape(name)}" src="data:image/png;base64,{value}"></figure>'
    return text + "</div></div>"


def sample(row):
    data = row["samples"]
    text = f'<h3>{escape(row["name"])}</h3>'
    text += gallery(
        [("Source", data["Input"])]
        + list(zip(["+65° reference", "−65° reference", "Rear reference"], data["Mesh"]))
    )
    for name in row["views"]:
        if name in ("Stage 19", "Atlas-64"):
            continue
        text += f"<b>{escape(name)}</b>"
        text += gallery(list(zip(["+65°", "−65°", "Rear"], data[name])))
    text += "<p>Reconstructed voxels at another withheld angle</p>"
    text += gallery([("Mesh", data["Other angle"])] + [(k, data[k + " 3D"]) for k in row["fields"]])
    return (
        text
        + f'<small><a href="{escape(row["source"],quote=True)}">Source</a> by {escape(row["author"])} · CC BY 4.0 · rendered and reconstructed</small>'
    )


def section():
    path = ROOT / "latest.json"
    if not path.exists():
        return "", ""
    run = json.loads(path.read_text())
    if run.get("test") and "Direct latents" in run["rows"][0]["views"] and NEW in run["rows"][0]["fields"]:
        return final(run)
    rows = run["rows"]
    purpose = "blind test" if run["test"] else "development"
    method = list(rows[0]["fields"])[-1]
    value = average(rows, "fields", method, "native_iou")
    base = average(rows, "fields", "Atlas-128", "native_iou")
    brief = f"<p>One-image study · {len(rows)} {purpose} meshes · {escape(method)} {value:.1%} voxel IoU · frozen Atlas-128 {base:.1%}.</p>"
    full = f'<section id="generation"><h2>One image to three views · {escape(run["name"])}</h2><p>{escape(run["description"])}</p>'
    full += f"<p>{len(rows)} {purpose} objects. Each model receives one RGB image and estimates its elevation. Target yaw offsets are +65°, −65° and 180°. All three target images come from the original mesh. The 3D scores use two additional camera angles at +119° and −119°.</p>"
    full += (
        "<h3>Requested views</h3>"
        + table(rows, "views")
        + "<h3>Reconstructed volume</h3>"
        + table(rows, "fields")
    )
    if "Four real images" in rows[0]["fields"]:
        full += "<p>The four-image control gets three actual mesh renders at the requested offsets. It measures the benefit of genuine new observations. The codec ceiling measures compression of known target images.</p>"
    for i, row in enumerate(rows[:4]):
        if "samples" in row:
            if i:
                full += f'<details><summary>{escape(row["name"])}</summary>'
            full += sample(row)
            if i:
                full += "</details>"
    return brief, full + "</section>"


GENERATED = "Three predicted views"
NEW = "Atlas-128 + views"
BASE = "Atlas-128"


def interval(rows, key, label, metric):
    import numpy as np

    delta = np.array([r[key][label][metric] - r[key][BASE][metric] for r in rows])
    sample = np.random.default_rng(203).choice(delta, size=(5000, len(delta))).mean(1)
    lo, hi = np.quantile(sample, [0.025, 0.975])
    return f"{100*delta.mean():+.1f} points ({100*lo:+.1f} to {100*hi:+.1f}), {int((delta>0).sum())}/{len(rows)} improved"


def evidence(row):
    data = row["samples"]
    text = f'<h3>{escape(row["name"])}</h3>'
    text += gallery(
        [("One input", data["Input"])]
        + list(zip(["+65° reference", "−65° reference", "Rear reference"], data["Mesh"]))
    )
    text += gallery(
        [("Frozen 3D at +119°", data[BASE + " 3D"])]
        + list(zip(["+65° frozen", "−65° frozen", "Rear frozen"], data[BASE]))
    )
    text += gallery(
        [("New 3D at +119°", data[NEW + " 3D"])]
        + list(zip(["+65° generated", "−65° generated", "Rear generated"], data[GENERATED]))
    )
    text += "<p>3D reconstruction at +119° · withheld from all models</p>"
    text += gallery(
        [("Mesh", data["Other angle"])] + [(k, data[k + " 3D"]) for k in ("Stage 19", "Atlas-64", BASE, NEW)]
    )
    text += "<details><summary>Direct image latents and final volume renders</summary>"
    for key in ("Direct latents", "Rendered reconstruction"):
        text += f"<b>{key}</b>" + gallery(list(zip(["+65°", "−65°", "Rear"], data[key])))
    text += "</details>"
    return (
        text
        + f'<small><a href="{escape(row["source"],quote=True)}">Mesh</a> by {escape(row["author"])} · CC BY 4.0 · rendered and reconstructed</small>'
    )


def development():
    text = '<details><summary>Generator trials on 24 development objects</summary><div class="scroll"><table><tr><th>Generator</th><th>RGB ↓</th><th>Detail ↓</th><th>Silhouette ↑</th></tr>'
    for name in (
        "latent4500",
        "latentfull",
        "rgbfull",
        "warpfull",
        "patch",
        "surfacefull",
        "pointsfull",
        "sharp",
        "diffuse",
        "cool",
        "contrast",
        "adapted",
    ):
        path = ROOT / (name + ".json")
        if not path.exists():
            continue
        rows = json.loads(path.read_text())["rows"]
        method = list(rows[0]["views"])[-1]
        label = {
            "latent4500": "Latents · 4,500 steps",
            "latentfull": "Latents · 18,000 steps",
            "adapted": "Shared surface · selected",
        }.get(name, method)
        values = [average(rows, "views", method, k) for k in ("rgb", "detail", "silhouette")]
        text += f"<tr><td>{escape(label)}</td><td>{values[0]:.4f}</td><td>{values[1]:.4f}</td><td>{values[2]:.1%}</td></tr>"
    text += "</table></div><p>Texture transfer stretched markings around corners. Adversarial sharpening introduced bright spots. Latent diffusion sometimes lost limbs. We chose the cleanest color and silhouette compromise before testing.</p>"
    for name, title in (
        ("combined", "Image features vs. shared volume"),
        ("jointfull", "Adding synthetic color residuals"),
    ):
        path = ROOT / (name + ".json")
        if path.exists():
            text += f"<h3>{title}</h3>" + table(json.loads(path.read_text())["rows"], "fields")
    return text + "</details>"


def final(run):
    rows = run["rows"]

    combined = rows
    repeat = ROOT / "repeat.json"
    if repeat.exists():
        second = json.loads(repeat.read_text())
        if second["signature"] == run["signature"]:
            combined = rows + second["rows"]

    def metric(k, name=NEW):
        return average(combined, "fields", name, k)

    brief = f'<p>One photo → three generated views → 128³ voxels. On {len(combined)} held-out files, surface F1 rose from {metric("native_f1",BASE):.1%} to {metric("native_f1"):.1%} and thin recall from {metric("native_thin",BASE):.1%} to {metric("native_thin"):.1%}.</p>'
    brief += summary_strip(rows[3])
    brief += f'<small><a href="{escape(rows[3]["source"],quote=True)}">{escape(rows[3]["name"])}</a> · {escape(rows[3]["author"])} · CC BY 4.0 · rendered and reconstructed</small>'
    full = '<section id="generation"><h2>One image to three viewpoints</h2>'
    if len(combined) > len(rows):
        full += pooled(combined)
    full += "<p>One 256 × 256 RGB input. The network estimates elevation, sets a reference yaw and predicts two side views at 10° elevation and a rear view at 25°. Multiple real photos still go directly to the collection model.</p>"
    full += '<p>These are upright, centered, orthographic mesh renders. Unseen textures, fine legs and obscured shapes remain uncertain. Center the object tightly with a small margin. Off-center framing hurt every model. <a href="http://127.0.0.1:8765/data/atlas-photos.html">See nine real photos</a> without ground truth.</p>'
    for i, row in enumerate(rows[:8]):
        if i:
            full += f'<details><summary>{escape(row["name"])}</summary>'
        full += evidence(row)
        if i:
            full += "</details>"
    full += '<h2 id="scores">First test · 48 TRELLIS files</h2><p>We chose settings on a separate 24-object panel and excluded training files by ID and SHA-256. The first eight test examples appear in dataset order. The three generated images are predictions. The rendered reconstruction shows what survived the 3D decoder.</p>'
    full += "<h3>At the requested angles</h3>" + table(
        rows, "views", ["Stage 19", "Atlas-64", BASE, "Direct latents", "Rendered reconstruction", GENERATED]
    )
    full += '<div class="scroll"><table><tr><th>Target</th><th>Frozen RGB ↓</th><th>New RGB ↓</th><th>Frozen silhouette ↑</th><th>New silhouette ↑</th></tr>'
    for j, label in enumerate(("+65°", "−65°", "Rear")):
        full += f"<tr><td>{label}</td>"
        for k in ("rgb", "silhouette"):
            for method in (BASE, GENERATED):
                v = mean(r["angles"][method][j][k] for r in rows)
                full += f"<td>{v:.4f}</td>" if k == "rgb" else f"<td>{v:.1%}</td>"
        full += "</tr>"
    full += "</table></div><h3>From the reconstructed 3D field</h3>"
    full += "<p>RGB, detail and silhouette use two more unseen angles (+119° and −119°). Voxel overlap uses a 128³ reference lattice with yaw alignment for scoring. Surface F1 and thin recall allow a one-cell neighborhood. The four-image reference receives three real additional views with known relative offsets.</p>"
    full += table(rows, "fields", ["Stage 19", "Atlas-64", BASE, "Three codes", "Four real images", NEW])
    full += "<p>Paired changes against frozen Atlas-128 with 95% bootstrap intervals over objects</p><ul>"
    for key, method, k, label in (
        ("views", GENERATED, "silhouette", "Silhouette overlap"),
        ("fields", NEW, "native_iou", "Voxel overlap"),
        ("fields", NEW, "native_f1", "Surface F1"),
        ("fields", NEW, "native_thin", "Thin recall"),
    ):
        full += f"<li>{label} · {interval(rows,key,method,k)}</li>"
    full += "</ul><details><summary>How much do the three image codes help on their own?</summary><p>A separate predictor generates 16 × 32 × 32 codes per requested view. A frozen image codec decodes previews for scoring. The 3D adapter reads codes directly and uses the same weights in all three rows.</p>"
    full += table(rows, "fields", ["No view codes", "Two codes", "Three codes"]) + "</details>"
    full += '<h3 id="single-architecture">Single-image architecture</h3><ol><li>Estimate foreground, elevation, front and back depth, and uncertainty from RGB.</li><li>Lift the image into an upright 64³ feature grid. A 3D U-Net predicts density, surface color and seven learned channels. Training uses 24,000 distinct meshes across two banks.</li><li>Composite the same grid from three directions. A 2D network refines each image at 256². It also exposes spatial codes before decoding.</li><li>Project these codes, rotate the shared grid and measure synthetic color residuals separately from observed pixels. A learned correction combines all three signals at 64³ and updates eight child voxels per cell at 128³.</li></ol>'
    live = ROOT / "live.json"
    if live.exists():
        from statistics import median

        audit = json.loads(live.read_text())
        repeat_live = ROOT / "repeat-live.json"
        if repeat_live.exists() and len(combined) > len(rows):
            audit += json.loads(repeat_live.read_text())
        if [r["id"] for r in combined[: len(audit)]] == [r["id"] for r in audit]:
            full += f'<p><small>Local HTTP check · {len(audit)} inputs · median {median(r["seconds"] for r in audit):.2f} s per request including the returned field and previews. Maximum voxel overlap deviation after FP16 transfer was {100*max(r["delta"] for r in audit):.3f} points.</small></p>'
    return brief, full + similarity(run) + occluded(rows) + extra_checks(
        rows
    ) + development() + "</section>" + rotation(rows)


def extra_checks(rows):
    text = ""
    path = ROOT / "collection.json"
    if path.exists():
        groups = json.loads(path.read_text())
        data = []
        for i, row in enumerate(rows):
            methods = {"1 real + 3 generated": row["fields"][NEW]}
            for n, results in groups.items():
                assert results[i]["id"] == row["id"]
                methods[n + " real"] = results[i]["fields"][BASE]
            data.append(dict(fields=methods))
        text += (
            "<h3>Would another photo help?</h3><p>The same objects and two scoring angles, with no camera inputs. The real-image rows use nested sets with a side view added first and a rear view last. Only the first row uses synthetic views.</p>"
            + table(data, "fields")
        )
        text += "<details><summary>Multi-image controls against the older models</summary>"
        for n, results in groups.items():
            text += f"<h3>{n} real images</h3>" + table(results, "fields", ["Stage 19", "Atlas-64", BASE])
        text += "</details>"
    path = ROOT / "stress.json"
    if path.exists():
        groups = json.loads(path.read_text())
        text += "<details><summary>What changes with the input photo?</summary><p>Each condition uses the same 48 test objects. The off-center test keeps the reference object centered, so a misplaced reconstruction is penalized. Three rows change the source camera. None were used to tune weights.</p>"
        for name, results in groups.items():
            assert [r["id"] for r in results] == [r["id"] for r in rows]
            text += f"<h3>{escape(name)}</h3>" + table(results, "fields")
        text += "</details>"
    return text


def rotation(rows):
    path = ROOT / "sweep.json"
    if not path.exists():
        return ""
    sweep = json.loads(path.read_text())
    assert [r["id"] for r in sweep] == [r["id"] for r in rows]
    text = '<section id="rotation"><h2>How far can the camera turn?</h2>'
    text += "<p>Choose a rotation to compare the predicted image with a render of the final 3D reconstruction. The camera stays at the estimated input elevation. The reference uses the true input elevation.</p>"
    text += "<style>.turn{display:flex;flex-wrap:wrap;gap:6px}.turn label{padding:5px 10px;background:#edf4f2;border-radius:6px;cursor:pointer}.turn input{position:absolute;opacity:0;width:1px}.turn input:focus-visible+label{outline:2px solid #184539}.turn input:checked+label{background:#125a4c;color:white}.turn>div{display:none;order:1;width:100%}.turn input:checked+label+div{display:block}</style>"
    for i, r in enumerate(sweep):
        if "pictures" not in r:
            continue
        text += f'<h3>{escape(rows[i]["name"])}</h3><div class="turn">'
        for a, pics in r["pictures"].items():
            key = f"turn-{i}-{a}"
            chosen = " checked" if a == "60" else ""
            text += f'<input type="radio" name="turn{i}" id="{key}"{chosen}><label for="{key}">{a}°</label>'
            text += gallery(
                list(zip(["Input", "Mesh", BASE, "Generated", "New 3D"], [r["source"], *pics]))
            ).replace("image/png", "image/jpeg")
        text += f'</div><small><a href="{escape(rows[i]["source"],quote=True)}">Mesh</a> by {escape(rows[i]["author"])} · CC BY 4.0 · rendered and reconstructed</small>'
    text += '<details><summary>Silhouette overlap by rotation · 1,104 target views</summary><div class="scroll"><table><tr><th>Yaw</th>'
    methods = list(sweep[0]["scores"]["15"])
    text += "".join(f"<th>{escape(k)}</th>" for k in methods) + "</tr>"
    for a in range(15, 181, 15):
        text += f"<tr><td>{a}°</td>"
        for method in methods:
            value = mean(
                v[method]["silhouette"] for r in sweep for k, v in r["scores"].items() if abs(int(k)) == a
            )
            text += f"<td>{value:.1%}</td>"
        text += "</tr>"
    text += "</table></div><p>Both directions at 15° increments, with one rear view per object. This separate rotation check uses the locked weights and the 48 test objects.</p></details>"
    return text + "</section>"


def occluded(rows):
    path = ROOT / "visibility.json"
    if not path.exists():
        return ""
    items = json.loads(path.read_text())
    assert [r["id"] for r in items] == [r["id"] for r in rows]
    text = "<h3>Can the network infer hidden colors?</h3>"
    text += "<p>After prediction, a ray through each target surface checks whether the same point was visible in the source camera. This diagnostic ignores transparent layers, excludes ambiguous depth differences and scores only opaque target pixels. Errors are averaged per object.</p>"
    text += '<div class="scroll"><table><tr><th>Mean absolute RGB error ↓</th><th>Visible in source</th><th>Hidden from source</th></tr>'
    for method in ("Stage 19", "Atlas-64", BASE, "Direct latents", "New 3D", GENERATED):
        text += f"<tr><td>{method}</td>"
        for group in ("Visible", "Hidden"):
            value = mean(r[group][method] for r in items if method in r[group])
            text += f"<td>{value:.4f}</td>"
        text += "</tr>"
    return text + "</table></div>"


def proximity(rows, file):
    neighbors = json.loads(file.read_text())
    assert [r["id"] for r in rows] == [r["id"] for r in neighbors]
    ranked = [r for n, r in sorted(zip(neighbors, rows), key=lambda pair: pair[0]["iou"])]
    filtered = [r for r, n in zip(rows, neighbors) if n["iou"] < 0.90]
    text = f"<p>{len(rows)-len(filtered)} of {len(rows)} files have a training neighbor with at least 90% coarse shape overlap. File hashes and object IDs are distinct. Similar geometry can occur under different names.</p>"
    text += '<div class="scroll"><table><tr><th>Subjects</th><th>Count</th><th>Frozen F1</th><th>New F1</th><th>Frozen IoU</th><th>New IoU</th></tr>'
    for name, subset in (
        ("All", rows),
        ("Below 90% overlap", filtered),
        ("Least similar half", ranked[: len(rows) // 2]),
    ):
        text += f"<tr><td>{name}</td><td>{len(subset)}</td>"
        for k in ("native_f1", "native_iou"):
            text += "".join(f'<td>{average(subset,"fields",m,k):.1%}</td>' for m in (BASE, NEW))
        text += "</tr>"
    return text + "</table></div>"


def similarity(run):
    path = ROOT / "neighbors.json"
    if not path.exists():
        return ""
    rows = run["rows"]
    text = "<h3>How unfamiliar were the shapes?</h3><p>After testing, we compared each reference against all 24,000 training shapes at 16³ resolution under four quarter-turns. This is a coarse similarity check. It cannot rule out reskins or rotated copies. The subsets below were defined after testing.</p>"
    text += proximity(rows, path)
    repeat = ROOT / "repeat.json"
    if repeat.exists():
        second = json.loads(repeat.read_text())
        if second["signature"] == run["signature"]:
            more = second["rows"]
            assert len({r["id"] for r in rows + more}) == len(rows) + len(more)
            text += "<h3>Independent repeat · 48 additional TRELLIS files</h3><p>Same weights and camera schedule, a new sample of files after the similarity check. No model selection on this group.</p>"
            text += table(more, "views") + table(more, "fields")
            p = ROOT / "replication-neighbors.json"
            if p.exists():
                text += proximity(more, p)
            text += "<details><summary>First two examples in the repeat</summary>"
            for row in more[:2]:
                text += sample(row)
            text += "</details>"
    return text


def summary_strip(row):
    import base64, io
    from PIL import Image

    def shrink(data):
        stream = io.BytesIO()
        im = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
        im.thumbnail((144, 144), Image.Resampling.LANCZOS)
        im.save(stream, format="JPEG", quality=85)
        return base64.b64encode(stream.getvalue()).decode("ascii")

    data = row["samples"]
    return (
        gallery(list(zip(["Input", "+65°", "−65°", "Rear"], map(shrink, [data["Input"], *data[GENERATED]]))))
        .replace("image/png", "image/jpeg")
        .replace("min-width:552px", "min-width:0;max-width:620px")
    )


def pooled(combined):
    wins = sum(r["fields"][NEW]["native_f1"] > r["fields"][BASE]["native_f1"] for r in combined)
    text = f"<p>Two held-out groups of 48 files. The same weights improved surface F1 on {wins} of {len(combined)} objects. The average color error fell, but some surfaces still lose local texture. Two real images remain more informative than these three predictions.</p>"
    text += "<details><summary>Combined results and training-shape similarity</summary>"
    text += "<h3>Requested views</h3>" + table(
        combined, "views", ["Stage 19", "Atlas-64", BASE, "Rendered reconstruction", GENERATED]
    )
    text += "<h3>Reconstructed volume</h3>" + table(combined, "fields", ["Stage 19", "Atlas-64", BASE, NEW])
    files = [ROOT / "neighbors.json", ROOT / "replication-neighbors.json"]
    if all(f.exists() for f in files):
        matches = [r for f in files for r in json.loads(f.read_text())]
        assert [r["id"] for r in matches] == [r["id"] for r in combined]
        subset = [r for r, n in zip(combined, matches) if n["iou"] < 0.9]
        far = [r for _, r in sorted(zip(matches, combined), key=lambda pair: pair[0]["iou"])][
            : len(combined) // 2
        ]
        text += f'<p>After excluding {len(combined)-len(subset)} close matches at 16³ resolution, surface F1 changed from {average(subset,"fields",BASE,"native_f1"):.1%} to {average(subset,"fields",NEW,"native_f1"):.1%}. On the least similar half F1 changed from {average(far,"fields",BASE,"native_f1"):.1%} to {average(far,"fields",NEW,"native_f1"):.1%}. Exact voxel overlap stayed nearly flat ({average(far,"fields",BASE,"native_iou"):.2%} to {average(far,"fields",NEW,"native_iou"):.2%}). These are exploratory subsets.</p>'
    text += (
        "<p>Paired surface F1 change · "
        + interval(combined, "fields", NEW, "native_f1")
        + ". The interval uses 5,000 bootstrap samples.</p>"
    )
    return text + "</details>"
