"""Single-image audit on extra TRELLIS sources excluded from training and model selection."""

import json
from html import escape
from pathlib import Path

import numpy as np
import torch
from precision.scale_data import NOVEL
from precision.scale_eval import Model, picture
from radiance_cycle.mesh import load_object, render_mesh
from radiance_cycle.core import render_field
from compact_geometry import write_html
from . import PROJECT, WORK
from .mesh_bank import INBOX, iter_catalog, source
from .audit import RECIPE
from .scenes import BG, RIG, hashes
from .benchmark import controls
from .pose import load_pose
from .register import register
from .local import decoder, refinements
from .framing import normalize, load_framing, plain_background
from .surface import preserve
from .report import publish

ROWS = (75240, 75235, 75293)


def check():
    data = PROJECT / "data"
    legacy = torch.load(data / "99/runs/width164/dataset.pt", map_location="cpu", weights_only=True)["specs"]
    legacy += list(map(json.loads, (data / "105/sources.jsonl").open()))
    assert len(legacy) == 8234
    prior = {s.get("source_sha256") for s in legacy}
    prior_ids = {s.get("id") for s in legacy}
    exclude = prior | set(hashes())
    if (WORK / "native/sources.jsonl").exists():
        exclude.update(json.loads(row)["source_sha256"] for row in (WORK / "native/sources.jsonl").open())
    rows = {r["trellis"]["row"]: r for r in iter_catalog()}
    recipe = json.loads(RECIPE.read_text())
    for i in ROWS:
        item = rows[i]
        assert i not in recipe["rows"] + recipe["independent_rows"]
        assert item["source_sha256"] not in exclude and item["id"] not in prior_ids
        path = INBOX / Path(item["path"]).name
        if not path.exists():
            source.fetch(dict(item, path=str(path)), 2 * source.MIB)
        assert source.digest(path) == item["source_sha256"]
        yield item, path


@torch.inference_mode()
def run():
    torch.cuda.set_per_process_memory_fraction(0.45)
    model = Model("cuda")
    config = json.loads((WORK / "viewer.json").read_text()) if (WORK / "viewer.json").exists() else {}
    net = load_pose(path=WORK / config.get("pose", "pose.pt"))
    if config.get("ensemble"):
        from .pose import Ensemble

        net = Ensemble(net, load_pose(path=WORK / "adapt.pt"))
    if config.get("one"):
        from .correction import load_correction

        one = load_correction("one.pt")[0]
    head, step = decoder(config.get("head", "atlas128.pt"), "cuda")
    assert step in (6000, 10000)
    extras = refinements(config.get("weights", {}), "cuda")
    frames = load_framing("cuda") if "framing.pt" in config.get("weights", {}) else None
    html = """<section><h2>Unseen TRELLIS objects · one versus three images</h2>
    <p>The first reconstruction uses only input 1. The second uses all three images, with angles estimated from pixels.
    The other columns show a new camera angle. The reference comes from the original mesh.
    All predictions are ray renders of the reconstructed voxel fields.</p>
    <p>Raw Atlas-128 uses the frozen 64³ estimate as a starting point.
    The viewer version of Atlas-128 also preserves a coarse surface point in its most likely finer voxel and blends the single-view depth prior.
    This can keep a wing intact or preserve a mistake.</p>"""
    for item, path in check():
        obj = load_object(dict(path=path, upright=None))

        def mesh(cam):
            view = render_mesh(obj, *cam, 256)
            rgb = view[..., :3] * view[..., 3:] + np.array(BG) * (1 - view[..., 3:])
            return torch.tensor(rgb, dtype=torch.float32, device="cuda")[None]

        rgb = torch.cat([mesh(cam) for cam in RIG])
        html += f'<h3>{escape(item["name"])}</h3>'
        html += '<div class="gallery" style="--columns:3;min-width:0;max-width:500px">'
        for i, im in enumerate(rgb):
            html += f'<figure><figcaption>Input {i+1}</figcaption><img alt="Input {i+1}" src="data:image/png;base64,{picture(im[None])}"></figure>'
        html += "</div>"
        refs = [mesh(cam) for cam in NOVEL]
        for count in (1, 3):
            source_images = rgb[:count].flip(0)
            before = plain_background(source_images)
            if frames is not None:
                source_images = (
                    normalize(frames, source_images, "selective")
                    if count > 1
                    else plain_background(source_images)
                )
            if count == 1 and config.get("one"):
                from .inclination import camera_prior, single_prediction

                ids, cams, selected = [0], camera_prior(net, source_images), source_images
            elif config.get("joint"):
                from .alignment import refine_collection

                ids, cams, selected = refine_collection(
                    net, source_images, not torch.equal(before, source_images)
                )
            else:
                ids, cams = register(net, source_images)
                selected = source_images[ids]
            stage, coarse = controls(model, selected, cams)
            fine = head(coarse, selected, cams)
            anchored = (
                single_prediction(one, coarse, fine, selected, cams)
                if count == 1 and config.get("one")
                else preserve(coarse, fine, count == 1)
            )
            for layer in extras:
                anchored = layer(anchored, selected, cams)
            # Align only the azimuth gauge for scoring, never for reconstruction.
            offset = cams[0][0] - RIG[count - 1 - ids[0]][0]
            html += f"<h4>{count} image" + ("s" if count == 3 else "") + "</h4>"
            for idx, (yaw, pitch) in enumerate(NOVEL):
                images = {"Mesh reference": refs[idx]}
                for label, field in [
                    ("Stage 19", stage),
                    ("Atlas-64", coarse),
                    ("128 raw", fine),
                    ("128 viewer", anchored),
                ]:
                    images[label] = render_field(
                        field, yaw + offset, pitch, side=256, steps=128, alpha_aware=True
                    )
                if idx:
                    html += "<details><summary>Second withheld angle</summary>"
                html += '<div class="scroll"><div class="gallery" style="--columns:5;min-width:900px">'
                for label, im in images.items():
                    html += f'<figure><figcaption>{label}</figcaption><img alt="{label}" src="data:image/png;base64,{picture(im)}"></figure>'
                html += "</div></div>"
                if idx:
                    html += "</details>"
        url = escape(item["trellis"]["file_identifier"], quote=True)
        html += f'<small><a href="{url}">{escape(item["name"])}</a> by {escape(item["objaverse"]["author"])} · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> · rendered and reconstructed · TRELLIS row {item["trellis"]["row"]} · SHA-256 {item["source_sha256"][:16]}</small>'
        print(item["name"], flush=True)
    html += "<p>Source IDs and SHA-256 hashes were checked against both legacy training lists and the Atlas training pool. These three objects also sit outside validation and test. Similar objects or re-exports may still exist. These images use the local viewer weights.</p></section>"
    write_html(WORK / "unseen.html", html)
    publish("Viewer examples refreshed with the selected weights. Evaluating learned refinements.")


if __name__ == "__main__":
    run()
