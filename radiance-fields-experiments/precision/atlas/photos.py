"""Local, attributed qualitative viewer audit on the existing CC0 photograph collection."""

import json
from html import escape
import numpy as np
from PIL import Image, ImageOps
import torch
from compact_geometry import ROOT, write_html
from novel_view_internet_report import prepare_photo
from precision.viewer import Model
from precision.scale_eval import picture
from radiance_cycle.core import render_field
from . import WORK
from .local import Local, CONFIG
from .framing import plain_background
from .report import HEADER, CSS, publish


@torch.inference_mode()
def run():
    torch.cuda.set_per_process_memory_fraction(0.48)
    images = ROOT / "photo-inputs"
    config = json.loads(CONFIG.read_text())
    viewer = Local(Model("cuda"), config)
    html = HEADER + "<title>Atlas · Photographs</title><style>" + CSS + "</style><body>"
    html += """<header>3D latents · camera estimates from RGB</header><h1>Object photographs</h1>
    <p>The viewer receives one square 256 px input per object. These local CC0 photographs have no reference views or verified 3D shape. The far side is a prediction. Plain backgrounds are estimated at the image border. A failed mask can turn the background into a solid block.</p>"""
    for i, entry in enumerate(json.loads((images / "sources.json").read_text())):
        with Image.open(images / (entry["id"] + ".jpg")) as f:
            photo = prepare_photo(ImageOps.exif_transpose(f).convert("RGB"), 256)
        rgb = torch.from_numpy(np.array(photo)[::-1].copy())[None].float() / 255
        previews = []
        _, fields, cams, preferred = viewer.reconstruct(rgb, previews)
        html += f'<section><h2>{escape(entry["title"])}</h2>'
        labels = ["Atlas-128", "Atlas-64", "Stage 19"]
        html += f"<p>Viewer default · {labels[preferred]} · input elevation {cams[0][1]:.1f}°</p>"
        if previews:
            from .views.report import gallery

            html += "<h3>Single-image predictions</h3>"
            html += gallery(
                [("Input", picture(rgb))]
                + [
                    (label, picture(image[None]))
                    for label, image in zip(("+65°", "−65°", "Rear"), previews[0])
                ]
            )
        for offset in [40, 145]:
            row = {
                "Original" if offset == 40 else "Preprocessed": rgb if offset == 40 else plain_background(rgb)
            }
            for idx in (2, 1, 0):
                row[labels[idx]] = render_field(
                    fields[idx], cams[0][0] + offset, 18, side=200, steps=128, alpha_aware=True
                )
            html += f'<h3>Yaw change · {offset}°</h3><div class="scroll"><div class="gallery" style="--columns:4">'
            for name, img in row.items():
                html += f'<figure><figcaption>{name}</figcaption><img loading="lazy" alt="{name}" src="data:image/png;base64,{picture(img)}"></figure>'
            html += "</div></div>"
        html += f'<small><a href="{escape(entry["source"],quote=True)}">Original photo</a> · {escape(entry["credit"])} · {escape(entry["license"])}</small></section>'
        print(entry["id"], cams, flush=True)
    write_html(WORK / "photos.html", html + "</body></html>")
    publish("Photograph examples refreshed using the current viewer weights.")


if __name__ == "__main__":
    run()
