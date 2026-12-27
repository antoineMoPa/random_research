"""Publish the current experiment and its paired comparisons to the two board attachments."""

import argparse
from datetime import datetime
from html import escape
import json
from statistics import mean

from compact_geometry import TASK, write_html
from precision.report import LATEST
from . import WORK

CSS = """body{font:16px/1.5 system-ui,sans-serif;color:#18343d;background:#f6f8f7;margin:0 auto;max-width:1150px;padding:20px}
h1,h2{letter-spacing:-.035em;line-height:1.18;margin:.5em 0}h1{font-size:clamp(25px,4vw,42px)}h2{font-size:22px}
small,header,b{color:#156552}p{max-width:84ch}section{margin:22px 0;background:white;border:1px solid #d9e5e0;padding:16px;border-radius:12px}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:7px 9px;border-bottom:1px solid #dbe5e0;text-align:right}th:first-child,td:first-child{text-align:left}
th{font-size:14px}tr:last-child{background:#edf7f4}figure{margin:0}img{display:block;width:100%;height:auto;border-radius:4px}
.gallery{display:grid;grid-template-columns:repeat(var(--columns),1fr);gap:5px;min-width:670px}
figcaption{font-size:13px;font-weight:600}summary{cursor:pointer;color:#156552;font-weight:600;padding:7px 0}
nav{display:flex;flex-wrap:wrap;gap:8px 20px;margin:12px 0}a{color:#126651}nav a{font-weight:600}
h3{font-size:17px}.gallery img{background:#11131a}details{padding:4px 0}small{line-height:1.25}"""
HEADER = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
METRICS = ["rgb", "detail", "silhouette", "thin", "surface"]
LABELS = ["RGB ↓", "Detail ↓", "Silhouette ↑", "Thin recall ↑", "Surface F1 ↑"]


def averages(rows):
    return {
        method: {metric: mean(row["scores"][method][metric] for row in rows) for metric in METRICS}
        for method in rows[0]["scores"]
    }


def table(values):
    html = '<div class="scroll"><table><thead><tr><th>Reconstruction</th>'
    html += "".join(f"<th>{label}</th>" for label in LABELS) + "</tr></thead><tbody>"
    for method, scores in values.items():
        html += f"<tr><td>{escape(method)}</td>"
        html += (
            "".join(
                f"<td>{scores[key]:.4f}</td>" if i < 2 else f"<td>{scores[key]:.1%}</td>"
                for i, key in enumerate(METRICS)
            )
            + "</tr>"
        )
    return html + "</tbody></table></div>"


def gallery(rows):
    html = ""
    for row in rows:
        if "images" not in row:
            continue
        images = row["images"]
        if "display" in row:
            method = list(row["scores"])[-1]
            images = {
                label: images[key]
                for key, label in [
                    ("Input", "One input"),
                    ("Reference", "Mesh reference"),
                    ("Stage 19 RGB", "Stage 19"),
                    ("Atlas-64 RGB", "Atlas-64"),
                    (method, "Atlas-128"),
                ]
            }
        html += f'<h3>{escape(row.get("display",row["name"]))} · {escape(row["group"])}</h3><div class="scroll"><div class="gallery" style="--columns:{len(images)}">'
        for name, data in images.items():
            html += f'<figure><figcaption>{escape(name)}</figcaption><img loading="lazy" alt="{escape(name)}" src="data:image/png;base64,{data}"></figure>'
        html += "</div></div>"
        if "author" in row:
            html += f'<small><a href="{escape(row["url"],quote=True)}">Source</a> by {escape(row["author"])} · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> · rendered and reconstructed</small>'
    return html


def read_run(tag):
    return json.loads((WORK / (tag + ".json")).read_text())


def select_report(tag, method="Fusion anchored", test=None):
    config = read_run("viewer")
    for suffix in ("", "validation", "unseen"):
        assert method in read_run(tag + suffix)["rows"][0]["scores"]
    if test:
        assert read_run(test)["split"] == "test"
    summary = dict(tag=tag, method=method, test=test, weights=config["weights"])
    write_html(WORK / "selection.json", json.dumps(summary))


def comparison(rows, method):
    keys = ("rgb", "detail", "silhouette", "native_iou", "native_f1", "native_thin")
    metrics = ("RGB ↓", "Texture ↓", "Silhouette ↑", "Voxel IoU ↑", "Surface F1 ↑", "Thin recall ↑")
    html = (
        '<div class="scroll"><table><tr><th>Same inferred cameras</th>'
        + "".join(f"<th>{k}</th>" for k in metrics)
        + "</tr>"
    )
    for name, label in [("Stage 19 RGB", "Stage 19"), ("Atlas-64 RGB", "Atlas-64"), (method, "Atlas-128")]:
        html += f"<tr><td>{label}</td>"
        for i, key in enumerate(keys):
            value = mean(r["scores"][name][key] for r in rows)
            html += f"<td>{value:.4f}</td>" if i < 2 else f"<td>{value:.1%}</td>"
        html += "</tr>"
    return html + "</table></div>"


def paired_summary(rows, method):
    import numpy as np

    gen = np.random.default_rng(20261225)
    sample = gen.integers(len(rows), size=(10000, len(rows)))
    text = "<details><summary>How consistent are the gains over Atlas-64?</summary><p>Each object has equal weight. The 95% intervals resample whole objects in paired comparisons 10,000 times. Positive values favor Atlas-128.</p>"
    text += '<div class="scroll"><table><tr><th>Measure</th><th>Wins</th><th>Mean gain</th><th>95% interval</th></tr>'
    for key, label in [
        ("native_iou", "Exact voxel IoU"),
        ("native_f1", "Surface F1"),
        ("native_thin", "Thin recall"),
        ("silhouette", "Silhouette IoU"),
        ("rgb", "RGB error reduction"),
        ("detail", "Texture error reduction"),
    ]:
        gaps = np.array([r["scores"][method][key] - r["scores"]["Atlas-64 RGB"][key] for r in rows])
        lower = key in ("rgb", "detail")
        if lower:
            gaps = -gaps
        lo, hi = np.quantile(gaps[sample].mean(1), [0.025, 0.975])

        def fmt(value):
            return f"{value:+.4f}" if lower else f"{100*value:+.1f} pp"

        text += f"<tr><td>{label}</td><td>{int((gaps>0).sum())}/{len(rows)}</td><td>{fmt(gaps.mean())}</td><td>{fmt(lo)} to {fmt(hi)}</td></tr>"
    return (
        text
        + "</table></div><p>pp means percentage points. An interval spanning zero leaves the direction of the average change uncertain.</p></details>"
    )


def stress_tests(held, method):
    html = ""
    counts = [1, 2, 3, 4, 6]
    if all((WORK / f"testtake{n}.json").exists() for n in counts):
        suffixes = [
            suffix
            for suffix in ("", "b", "c")
            if all((WORK / f"testtake{n}{suffix}.json").exists() for n in counts)
        ]
        matched = [
            [row for suffix in suffixes for row in read_run(f"testtake{n}{suffix}")["rows"]] for n in counts
        ]
        ids = [[r["name"] for r in rows] for rows in matched]
        if all(series == ids[0] for series in ids) and set(ids[0]) <= {r["name"] for r in held}:
            html += f'<section id="views"><h2>How many images help?</h2><p>The same {len(set(ids[0]))} test meshes had at least six inputs. Each larger set includes the previous images. The reference angles stay fixed. Results average {len(suffixes)} source orderings per mesh. This repeats the same six images for objects with only six available.</p>'
            summary = {}
            for n, subset in zip(counts, matched):
                name = str(n) + " image" + ("s" if n > 1 else "")
                summary[name] = {
                    method: {
                        key: mean(r["scores"][method][key] for r in subset)
                        for key in subset[0]["scores"][method]
                    }
                }
            html += '<div class="scroll"><table><tr><th>Atlas-128</th><th>RGB ↓</th><th>Texture ↓</th><th>Silhouette ↑</th><th>Voxel IoU ↑</th><th>Thin recall ↑</th></tr>'
            for name, value in summary.items():
                row = value[method]
                html += f'<tr><td>{name}</td><td>{row["rgb"]:.4f}</td><td>{row["detail"]:.4f}</td><td>{row["silhouette"]:.1%}</td><td>{row["native_iou"]:.1%}</td><td>{row["native_thin"]:.1%}</td></tr>'
            html += "</table></div><details><summary>Paired baseline results</summary>"
            for subset in matched:
                html += f'<h3>{escape(subset[0]["group"])}</h3>' + comparison(subset, method)
            html += "</details></section>"
    for tag, title, desc in [
        (
            "testtake0",
            "Changing crop and scale",
            "Each image has a different translation and zoom. The same models must recover framing from the pixels.",
        ),
        (
            "uploadstest",
            "8-bit upload check",
            "Colors are rounded to 8-bit RGB and sorted like local uploads. The main test uses the original half-precision mesh renders.",
        ),
    ]:
        if (WORK / (tag + ".json")).exists():
            subset = read_run(tag)["rows"]
            if [r["name"] for r in subset] == [r["name"] for r in held]:
                html += (
                    f"<details><summary>{title}</summary><section><p>{desc}</p>"
                    + comparison(subset, method)
                    + "</section></details>"
                )
    if (WORK / "viewer-check.json").exists() and (WORK / "uploadstest.json").exists():
        live = read_run("viewer-check")
        reference = read_run("uploadstest")["rows"]
        if [r["name"] for r in live] == [r["name"] for r in reference]:
            diffs = [
                abs(a["scores"][method]["native_iou"] - b["scores"][method]["native_iou"])
                for a, b in zip(live, reference)
            ]
            html += f"<p><small>Local viewer audit · {len(live)} responses checked. The largest difference in Atlas-128 overlap between the 8-bit benchmark and returned FP16 volumes was {100*max(diffs):.3f} percentage points.</small></p>"
    return html


def selected_panel(selection):
    method = selection["method"]
    tag = selection["tag"]
    test = selection.get("test")
    held = read_run(test or tag + "validation")["rows"]
    purpose = "final test" if test else "validation"

    def metric(name, key):
        return mean(r["scores"][name][key] for r in held)

    summary = f"""<p>{len(held)} TRELLIS objects · {purpose} · 2–12 images each<br>
    Exact voxel IoU <b>{metric(method,"native_iou"):.1%}</b> vs {metric("Atlas-64 RGB","native_iou"):.1%} for Atlas-64.
    Thin recall <b>{metric(method,"native_thin"):.1%}</b> vs {metric("Atlas-64 RGB","native_thin"):.1%}.</p>"""
    body = f"""<section><h2>Selected model · {len(held)} irregular collections · {purpose}</h2>
    <p>{"Weights were locked before testing." if test else "Used for model selection."} Two novel views per object. All models receive the same images with angles inferred from RGB alone.
    The scoring code aligns global yaw to one source. Wrong relative angles and elevations count against the reconstruction.</p>"""
    body += comparison(held, method)
    if test:
        body += f'<p>Mean relative yaw error was {mean(r["yaw"] for r in held):.1f}°. Mean pitch error was {mean(r["pitch"] for r in held):.1f}°. Exact surface overlap and color improved. Fine texture remains soft, and thin wires can still disappear.</p>'
        body += paired_summary(held, method)
    body += "<p>RGB measures foreground color error. Texture measures error in the 5-pixel high-pass residual inside the object. Silhouette measures outline overlap. Voxel IoU requires exact overlap with the 128³ mesh surface. F1 and thin recall allow a one-cell tolerance. Higher recall can also come from adding excess material.</p>"
    if test:
        body += "<details><summary>Results by number of images · different objects in each group</summary>"
        for group in dict.fromkeys(r["group"] for r in held):
            subset = [r for r in held if r["group"] == group]
            body += f"<h3>{escape(group)} · {len(subset)} objects</h3>" + comparison(subset, method)
        body += "</details>"
    body += "<p>These synthetic, upright, orthographic renders have clean backgrounds. Clutter, perspective, occlusion and symmetric objects can still confuse the camera estimates.</p></section>"
    if test:
        body += (
            '<section id="examples"><h2>First six test objects</h2><p>One example per input count, in dataset order. The reference angle was withheld.</p>'
            + gallery(held[:6])
            + "</section>"
        )
    if test:
        body += stress_tests(held, method)
    examples = read_run(tag + "unseen")["rows"]
    body += "<section><h2>Matched inputs · 24 separate objects</h2><p>This panel was reused for model selection. Each trio includes the single image. The model infers elevation for one image and assumes the standard angle for estimates close to it. The trios use the familiar three-view layout in shuffled order.</p>"
    for group in dict.fromkeys(r["group"] for r in examples):
        body += f"<h3>{escape(group)}</h3>" + comparison([r for r in examples if r["group"] == group], method)
    body += "</section>"
    if (WORK / (tag + "trained.json")).exists():
        trained = read_run(tag + "trained")["rows"]
        body += "<details><summary>Overfitting check · selected weights on 24 training and 24 unseen meshes</summary><section><p>Both sets use the same cameras and rendering process. Training examples come from the first pool of 12,000 originals. The groups differ in shape, material and difficulty, so a score gap alone cannot establish memorization.</p>"
        for cohort in (trained, examples):
            for group in dict.fromkeys(r["group"] for r in cohort):
                body += f"<h3>{escape(group)}</h3>" + comparison(
                    [r for r in cohort if r["group"] == group], method
                )
        body += "</section></details>"
    return summary, body


def publish(status):
    state = WORK / "current.json"
    result = read_run("current") if state.exists() else None
    config = read_run("viewer") if (WORK / "viewer.json").exists() else {}
    selection = read_run("selection") if (WORK / "selection.json").exists() else {}
    best = "Atlas-64"
    extra = panel = ""
    if config.get("mode") in ("multi", "all"):
        best = "Atlas-128 · RGB only"
        single = "Atlas-64" if config["mode"] == "multi" else "Atlas-128"
        extra = (
            "<p>Viewer default for 1–12 images · 256 × 256 RGB · 128³ voxels</p>"
            if config["mode"] == "all"
            else f"<p>Atlas-128 opens for 2–12 images. Single images open with {single}.</p>"
        )
        if selection and config["weights"] == selection["weights"]:
            numbers, panel = selected_panel(selection)
            extra += numbers
    from .views.report import section

    summary, study = section()
    if study:
        extra = summary
    if config.get("view_model"):
        best = "Atlas-128 · one photo to three views"
    stamp = datetime.now().astimezone().strftime("%d %b %Y · %H:%M %Z")
    intro = f"<header>3D latents · {stamp}</header><h1>{best}</h1>{extra}<p><b>Run status</b> · {escape(status)}</p>"
    body = (
        HEADER + "<title>Atlas · Update</title><style>" + CSS + "body{max-width:690px}</style><body>" + intro
    )
    write_html(
        TASK / "update.html",
        body
        + '<nav><a href="http://127.0.0.1:8765/data/latest.html">Full report</a><a href="http://127.0.0.1:8765/model-viewer/">Local viewer</a></nav></body></html>',
    )
    page = HEADER + "<title>Atlas · Reconstruction</title><style>" + CSS + "</style><body>" + intro
    if 'id="scores"' in study:
        turns = '<a href="#rotation">Rotate examples</a>' if 'id="rotation"' in study else ""
        page += (
            '<nav><a href="#generation">Predictions</a><a href="#scores">Results</a>'
            + turns
            + '<a href="#single-architecture">Architecture</a><a href="http://127.0.0.1:8765/model-viewer/">Local viewer</a></nav>'
        )
    elif selection.get("test") and panel:
        page += '<nav><a href="#examples">Test images</a><a href="#views">View counts</a><a href="#demo">One vs three</a><a href="#architecture">Architecture</a><a href="http://127.0.0.1:8765/model-viewer/">Local viewer</a></nav>'
    page += study
    if study:
        page += "<details><summary>Earlier Atlas-128 baseline and real multi-image experiments</summary>"
    page += panel
    if (WORK / "unseen.html").exists():
        page += '<div id="demo">' + (WORK / "unseen.html").read_text() + "</div>"
    if selection and (WORK / (selection["tag"] + ".json")).exists():
        page += (
            "<details><summary>Development examples · jet, tram, lift chair and cathedral</summary>"
            + gallery(read_run(selection["tag"])["rows"])
            + "</details>"
        )
    if (WORK / "gap.html").exists():
        page += (
            "<details><summary>Earlier checkpoints · training versus unseen objects · 48 meshes</summary>"
            + (WORK / "gap.html").read_text()
            + "</details>"
        )
    if result:
        rows = result["rows"]
        page += f'<details><summary>Most recent benchmark · {escape(result["title"])} · {escape(result.get("split","development"))}</summary>'
        preview = rows
        if result.get("split"):
            preview = []
        if any("images" in r for r in preview):
            page += (
                "<section><h2>Novel views</h2><p>The development panel shows one input per set. The reference and all predictions show the same withheld angle.</p>"
                + gallery(preview)
                + "</section>"
            )
        page += "<section><h2>Matched comparisons</h2>"
        if result.get("split"):
            page += f"<h3>TRELLIS panel · {len(set(r["name"] for r in rows))} objects</h3>" + table(
                averages(rows)
            )
        for group in dict.fromkeys(r["group"] for r in rows):
            subset = [r for r in rows if r["group"] == group]
            page += f"<h3>{escape(group)} · {len(subset)} objects</h3>" + table(averages(subset))
        page += f'<p>{escape(result["protocol"])}</p></section>'
        if "native_f1" in next(iter(rows[0]["scores"].values())):
            page += "<section><h2>Geometry on the 128³ mesh grid</h2><p>All methods are scored against the same 128³ mesh samples. The opacity threshold is 50% over one coarse spacing. F1 and thin recall allow one fine cell of error. IoU requires exact overlap.</p>"
            for group in dict.fromkeys(r["group"] for r in rows):
                subset = [r for r in rows if r["group"] == group]
                page += f'<h3>{escape(group)}</h3><div class="scroll"><table><tr><th>Model</th><th>IoU ↑</th><th>F1 ↑</th><th>Thin recall ↑</th></tr>'
                for method in rows[0]["scores"]:
                    page += (
                        f"<tr><td>{escape(method)}</td>"
                        + "".join(
                            f'<td>{mean(r["scores"][method][k] for r in subset):.1%}</td>'
                            for k in ("native_iou", "native_f1", "native_thin")
                        )
                        + "</tr>"
                    )
                page += "</table></div>"
            page += "</section>"
        page += "</details>"
        history = []
        for path in sorted(WORK.glob("*.json"), key=lambda path: path.stat().st_mtime):
            if path.name in ("current.json", "development.json"):
                continue
            info = json.loads(path.read_text())
            if "rows" not in info or "protocol" not in info:
                continue
            sample = [r for r in info["rows"] if r["group"] == "Irregular four" and "yaw" in r]
            if sample:
                label, quality = list(averages(sample).items())[-1]
                history.append(
                    (
                        info["title"]
                        + " · "
                        + label
                        + " · "
                        + str(round(mean(r["yaw"] for r in sample)))
                        + "°",
                        quality,
                    )
                )
        if history:
            page += (
                "<details><summary>Experiment history</summary><section><h2>Progress on irregular views</h2><p>Angles show mean absolute yaw error relative to the anchor. Smaller is better.</p>"
                + table(dict(history))
                + "</section></details>"
            )
    if study:
        page += "</details>"
    page += """
    <section id="architecture"><h2>Architecture</h2>
    <p><b>Stage 19</b> encodes 64 × 64 RGB images into a shared latent. Six generated views help decode the 64³ field.</p>
    <p><b>Atlas-64</b> adds a mask prior, local cell codes and image features projected into the volume. Eight rotations and reflections share weights. The decoder aligns their predictions and blends colors by opacity. Its weights stay frozen.</p>
    <p><b>Camera estimation</b> uses only the uploaded RGB pixels. A shared network matches features across pairs, estimates pitch and relative yaw, and looks for a familiar three-view layout. Absolute yaw is ambiguous for unfamiliar objects.</p>
    <p><b>Atlas-128</b> uses 256 × 256 local features and a 128³ output field. Training covered 24,000 original TRELLIS files and 8,000 two-object scenes. Depth estimates and their uncertainty condition the 3D network. Its newest pass uses 60,000 native mesh images from the second group of 12,000 objects. Holdouts are excluded from both.</p>"""
    if "sheets.pt" in config.get("weights", {}):
        page += "<p>For multiple inputs, a 3D network uses projected visibility and color errors to correct the 128³ field. Thin patches have extra training weight. The final volume blends 70% corrected opacity with 30% original opacity.</p>"
    if config.get("ensemble"):
        page += "<p>Two camera networks combine predictions for centered images. Independent crops use the first network and a learned framing correction. A single image uses predicted elevation, fixed yaw and a separate surface prior outside the familiar elevation range.</p>"
    if config.get("joint"):
        page += "<p>The viewer refines relative angles by checking that foreground rays project inside the other silhouettes. It also adjusts center and scale for independently framed images.</p>"
    if selection:
        page += "<p><b>Photo check</b> · <a href='http://127.0.0.1:8765/data/atlas-photos.html'>Nine photographs in the local viewer</a>. These are qualitative examples without ground-truth geometry.</p>"
        if selection["method"] == "Learned colors":
            page += "<p>A separate color network learns how to blend visible pixels from the input images. It leaves the opacity grid unchanged.</p>"
    write_html(LATEST, page + "</section></body></html>")


def record(result, status):
    text = json.dumps(result, allow_nan=False)
    write_html(WORK / (result["tag"] + ".json"), text)
    if not result.get("split"):
        write_html(WORK / "development.json", text)
    write_html(WORK / "current.json", text)
    publish(status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("status")
    parser.add_argument("--select")
    parser.add_argument("--method", default="Fusion anchored")
    parser.add_argument("--test")
    args = parser.parse_args()
    if args.select:
        select_report(args.select, args.method, args.test)
    publish(args.status)
