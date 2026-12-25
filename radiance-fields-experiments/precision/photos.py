"""Render the nine local reference photos through the selected 3D route."""

import json
from html import escape

import numpy as np
import torch
from PIL import Image, ImageOps

from compact_cell_detail import load_cell_model
from precision.infer import estimate
from compact_geometry import EXPERIMENT, ROOT, write_html
from compact_latent import offset_cameras
from compact_local_detail import DETAIL, geometry_models, pipeline, render_rgba
from precision.report import STYLE, model_name
from precision.projected import load_projected
from novel_view_internet_report import prepare_photo, image_tag


@torch.inference_mode()
def run():
    report = EXPERIMENT / "stage-19-internet-objects.html"
    selected = json.loads((DETAIL / "precision" / "selected.json").read_text())
    title = escape(model_name(selected))
    photo_dir = ROOT / "photo-inputs"
    sources = json.loads((photo_dir / "sources.json").read_text())
    parent, _, mask, _ = geometry_models("stage19-mask-lift")
    net = load_cell_model(DETAIL / "cells-image.pt")
    checkpoint = DETAIL / "precision" / f"{selected['decoder']}.pt"
    assert pipeline.training.digest(checkpoint) == selected["weights"][checkpoint.name]["sha"]
    decoder = load_projected(checkpoint, pipeline.training.digest(DETAIL / "cells-image.pt"), "cuda")
    cameras = offset_cameras(pipeline.ISO, 12, "rings")
    objects = []
    options = []
    for i, entry in enumerate(sources):
        with Image.open(photo_dir / (entry["id"] + ".jpg")) as f:
            photo = ImageOps.exif_transpose(f).convert("RGB")
        thumb = photo.copy()
        thumb.thumbnail((210, 180))
        prepared = prepare_photo(photo)
        images = torch.from_numpy(np.array(prepared)[::-1].copy()).cuda()[None, None].float() / 255
        bg = images.new_tensor(pipeline.BACKGROUND)
        images = torch.where(
            (pipeline.quantize(images) == pipeline.quantize(bg)).all(-1, keepdim=True), bg, images
        )
        latent = parent.encode_images(images, (pipeline.ISO,)).half().float()
        base = parent.reconstruct(latent, True, pipeline.ISO)
        selected_field = estimate(parent, mask, net, decoder, images, (pipeline.ISO,))
        name = escape(entry["title"])
        options.append(f'<option value="{i}">{name}</option>')
        html = f"""<article id="photo{i}" {'hidden' if i else ''}>
        <div class="photos">{image_tag(thumb,"Original photograph")}
        {image_tag(prepared,"64 by 64 model input","input")}
        <p><b>{name}</b><br>Photo and fitted input<br><small>{escape(entry["credit"])} ·
        <a href="{escape(entry["source"],quote=True)}">Source</a></small></p></div>"""
        for j, ring in enumerate(("Lower camera · 5° elevation", "Higher camera · 65° elevation")):
            html += f'<h3>{ring}</h3><div class="scroll"><div class="ring"><b>Yaw offset</b>'
            html += "".join(f"<small>+{a}°</small>" for a in range(0, 360, 60))
            for label, field in (("Stage 19", base), (title, selected_field)):
                html += f"<b>{label}</b>"
                for camera in cameras[j * 6 : (j + 1) * 6]:
                    pixels = render_rgba(field, camera)[0, ..., :3]
                    image = Image.fromarray(pipeline.quantize(pixels).flip(0).cpu().numpy())
                    html += image_tag(image, f"{label} · {name} · {camera[0]:.0f} degrees")
            html += "</div></div>"
        objects.append(html + "</article>")
    extra = """.ring{display:grid;grid-template-columns:100px repeat(6,1fr);align-items:center;gap:4px;text-align:center;min-width:650px}
    .ring img{width:100%;border-radius:7px}.ring b{font-size:14px;text-align:left}.photos{display:flex;align-items:center;gap:15px;flex-wrap:wrap;margin:18px 0}
    .photos p{flex:1;min-width:180px}.photos img{max-width:52%}.input{width:88px}a{color:#006859}"""
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Real photos · {title}</title><style>{STYLE}{extra}</style><body><main>
    <header><small>3D LATENTS &nbsp; / &nbsp; {title.upper()}</small><h1>One photo, twelve views</h1>
    <p>Compare Stage 19 and {title} at identical camera angles.</p></header>
    <section><label for="item">Object &nbsp;</label><select id="item">{''.join(options)}</select>
    {''.join(objects)}<p class="note">These photos were set aside from the project’s training set. Each input is fitted to 64 × 64 pixels. Both models assume the same starting camera. The other sides have no reference photos, so these views show predictions only.</p>
    </section></main><script>const item=document.getElementById("item");function display(){{
    document.querySelectorAll("article").forEach((a,i)=>a.hidden=i!==item.selectedIndex)}}item.onchange=display;display()</script></body></html>"""
    write_html(report, html)
    print(len(objects), len(html))


if __name__ == "__main__":
    run()
