"""Compare real internet photos with the retained novel-view and voxel models."""

import argparse
import base64
import hashlib
from html import escape
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from novel_view import BASELINE, CACHE, DATA, OUT, pipeline
from novel_view_infer import load_accepted_pipeline, load_pipeline


def image_tag(image, description, css_class=""):
    buffer = BytesIO()
    image.save(buffer, format="WEBP", lossless=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<img loading="lazy" decoding="async" class="{css_class}" alt="{escape(description)}" src="data:image/webp;base64,{encoded}">'


def prepare_photo(photo,side=64):
    """Match viewer aspect fitting, RGB composition, and bottom-up convention."""
    resized = ImageOps.contain(photo, (side, side), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (side, side), (17, 19, 26))
    canvas.paste(resized, ((side-resized.width)//2, (side-resized.height)//2))
    return canvas


def prepare_foreground(photo):
    """Estimate a smooth studio background from perimeter pixels and center the foreground."""
    from scipy import ndimage
    from skimage.color import rgb2lab

    photo = photo.copy()
    photo.thumbnail((384, 384), Image.Resampling.LANCZOS)
    pixels = np.asarray(photo)
    height, width = pixels.shape[:2]
    y, x = np.mgrid[-1:1:complex(height), -1:1:complex(width)]
    design = np.stack((np.ones_like(x), x, y, x*y, x*x, y*y), axis=-1)
    lab = rgb2lab(pixels / 255)
    border = (np.abs(x) > .88) | (np.abs(y) > .88)
    edge_design, edge_colors = design[border], lab[border]
    keep = np.ones(len(edge_design), dtype=bool)
    for _ in range(4):
        coefficients = np.linalg.lstsq(edge_design[keep], edge_colors[keep], rcond=None)[0]
        residual = np.linalg.norm(edge_design @ coefficients - edge_colors, axis=1)
        keep = residual <= np.quantile(residual, .85)
    error = np.linalg.norm(design @ coefficients - lab, axis=2)
    threshold = max(9, np.quantile(error[border], .94) + 4)
    mask = ndimage.binary_closing(error > threshold, iterations=1)
    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    mask &= sizes[labels] > max(height * width * .0005, sizes.max() * .006)
    if not mask.any():
        raise ValueError("No foreground detected in the studio photo")
    cropped = np.empty_like(pixels)
    cropped[:] = (17, 19, 26)
    cropped[mask] = pixels[mask]
    ys, xs = np.where(mask)
    object_image = Image.fromarray(cropped[ys.min():ys.max()+1, xs.min():xs.max()+1])
    fitted = ImageOps.contain(object_image, (56, 56), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (64, 64), (17, 19, 26))
    canvas.paste(fitted, ((64-fitted.width)//2, (64-fitted.height)//2))
    return canvas


def rendered_image(value):
    pixels = pipeline.quantize(value[..., :3].flip(0)).cpu().numpy()
    return Image.fromarray(pixels)


def render_voxels(field, cameras):
    return [rendered_image(pipeline.render_field(field, *camera, side=64, steps=48)[0]) for camera in cameras]


def training_input_hashes():
    from raster_cache import load_rasters
    source = load_rasters(CACHE, "source")
    return {hashlib.sha256(row.tobytes()).digest() for row in source}, len(source)


def training_mesh_specs():
    dataset = DATA / "105/runs/latent/dataset.pt"
    parent = json.loads((BASELINE / "provenance.json").read_text())
    if pipeline.training.digest(dataset) != parent['dataset_sha256']:
        raise ValueError("Unexpected training corpus for the accepted model")
    specs = torch.load(dataset, weights_only=True, map_location="cpu")['specs']
    return json.dumps(specs).casefold(), len(specs)


def prediction_table(prepared, accepted, experimental, cameras, title, device):
    pixels = np.asarray(prepared)[::-1].copy()
    source = torch.from_numpy(pixels).to(device)[None].float()/255
    accepted_images = accepted.candidate_images(source, cameras)
    baseline = accepted.parent.image_field(source)
    fused = accepted.image_field(source, candidate_images=accepted_images)
    experimental_latents = experimental.candidate_latents(source)
    experimental_images = experimental.candidate_images(source, cameras)
    experimental_field = experimental.image_field(source, candidate_latents=experimental_latents)
    rows = [
        ("Larger model alone", "Parent image-to-voxel → render", render_voxels(baseline, cameras)),
        ("V3c novel-view generator", "82.1 MB · direct image prediction", [rendered_image(v) for v in accepted_images[0]]),
        ("Current local viewer", "Parent + V3c spatial RGB fusion → render", render_voxels(fused, cameras)),
        ("V7 novel-view generator", "84.2 MB · direct image prediction", [rendered_image(v) for v in experimental_images[0]]),
        ("V7 latent fusion", "Experimental · ten latent views → voxels → render", render_voxels(experimental_field, cameras)),
    ]
    table_rows = []
    for route, detail, images in rows:
        cells = []
        for image, camera in zip(images, cameras, strict=True):
            description = f'{title}, {route}, yaw {camera[0]}, pitch {camera[1]}'
            cells.append(f'<td>{image_tag(image, description, "prediction")}</td>')
        table_rows.append(f'<tr><th scope="row">{escape(route)}<small>{escape(detail)}</small></th>{"".join(cells)}</tr>')
    headers = ''.join(f'<th scope="col">{yaw}° yaw<br><small>{pitch}° pitch</small></th>' for yaw,pitch in cameras)
    return f'<div class="scroll"><table><thead><tr><th scope="col">Prediction route</th>{headers}</tr></thead><tbody>{"".join(table_rows)}</tbody></table></div>'


@torch.inference_mode()
def main(source_directory, sources_path, report_path, device):
    source_directory = Path(source_directory)
    sources = json.loads(Path(sources_path).read_text())
    accepted = load_accepted_pipeline(device)
    experimental = load_pipeline(OUT, "spatial-latent-attention", device)
    cameras = accepted.cameras
    training_hashes, training_count = training_input_hashes()
    corpus_metadata, mesh_count = training_mesh_specs()
    panels = []
    metadata = []
    for entry in sources:
        photo_path = source_directory / f'{entry["id"]}.jpg'
        with Image.open(photo_path) as original:
            photo = ImageOps.exif_transpose(original).convert("RGB")
        prepared = prepare_photo(photo)
        pixels = np.asarray(prepared)[::-1].copy()
        digest = hashlib.sha256(pixels.tobytes()).digest()
        input_match = digest in training_hashes
        source_identifier = Path(entry['file']).stem.rsplit('_asset_', 1)[1] if '_asset_' in entry['file'] else entry['file']
        identifier_match = source_identifier.casefold() in corpus_metadata
        original_table = prediction_table(prepared, accepted, experimental, cameras, entry['title'], device)
        cutout_panel = ''
        isolated_digest = None
        if entry['id'] in ('vase', 'shoes', 'ship', 'bowl', 'mask', 'teapot'):
            isolated = prepare_foreground(photo)
            isolated_digest = hashlib.sha256(np.asarray(isolated)[::-1].tobytes()).hexdigest()
            isolated_table = prediction_table(isolated, accepted, experimental, cameras, entry['title']+' (isolated)', device)
            cutout_panel = f'''<details><summary>Compare with automatic foreground isolation</summary><p>The same photo is placed on the training-style dark background by estimating the studio background from its perimeter. The cutout can omit fine details.</p><figure>{image_tag(isolated,'Foreground-isolated 64 × 64 input','input')}<figcaption>Actual isolated input</figcaption></figure>{isolated_table}</details>'''
        thumb = photo.copy(); thumb.thumbnail((600, 600), Image.Resampling.LANCZOS)
        panels.append(f'''<article id="{escape(entry['id'])}"><header class="object-header"><div><h2>{escape(entry['title'])}</h2><p><a href="{escape(entry['source'], quote=True)}">Original photograph</a> · {escape(entry['credit'])} · <a href="https://creativecommons.org/publicdomain/zero/1.0/">CC0</a> · Commons upload {escape(entry['upload_date'])}</p></div><span class="sample-check">{'Training match found' if input_match or identifier_match else 'No exact raster or source-ID match'}</span></header>
<div class="sources"><figure>{image_tag(thumb,'Internet source photo','original')}<figcaption>Internet photograph</figcaption></figure><figure>{image_tag(prepared,'64 by 64 input to model','input')}<figcaption>Actual 64 × 64 model input</figcaption></figure></div>
{original_table}{cutout_panel}</article>''')
        metadata.append(dict(entry, photo_sha256=hashlib.sha256(photo_path.read_bytes()).hexdigest(), prepared_input_sha256=digest.hex(), exact_training_raster_match=input_match, source_identifier=source_identifier, training_source_identifier_match=identifier_match, isolated_input_sha256=isolated_digest))
        print(entry['title'], 'complete; exact training match:', input_match, flush=True)

    route_manifest = json.loads((OUT.parent.parent.parent / "model-viewer/published/local-weights.json").read_text())
    public_manifest = json.loads((OUT.parent.parent.parent / "model-viewer/published/weights.json").read_text())
    parent_mb = route_manifest['weight_bytes']/1e6
    aux_mb = route_manifest['novel_view']['weight_bytes']/1e6
    source_meta = json.dumps(dict(sources=metadata, training_rasters=training_count, training_mesh_specs=mesh_count, accepted_generator=accepted.generator_sha256, experimental_generator=experimental.generator_sha256, cameras=cameras),ensure_ascii=False).replace('<','\\u003c')
    nav = ''.join(f'<a href="#{escape(entry["id"])}">{escape(entry["title"])}</a>' for entry in sources)
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Internet objects · novel-view comparison</title><style>
:root{{font-family:Inter,system-ui,sans-serif;color:#202521;background:#f3f2ee;line-height:1.45}}body{{margin:0}}main{{max-width:1400px;padding:28px 24px 72px;margin:auto}}h1{{font-size:clamp(32px,4vw,48px);letter-spacing:-.04em;margin:.15rem 0}}h2{{margin:0;font-size:23px;letter-spacing:-.02em}}p{{margin:.45rem 0;color:#4a504c}}a{{color:#126b59}}.intro{{padding:20px 0 26px;border-bottom:1px solid #d2d5cf}}.weights{{display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin:20px 0}}.weight{{padding:14px 20px;background:white;border:1px solid #d3d8d0;border-radius:8px;min-width:180px}}.weight strong{{font-size:28px;display:block;letter-spacing:-.04em}}.weight span{{font-size:13px;color:#4d5751}}.total{{background:#d7e9e0;border-color:#a5c9bb}}nav{{display:flex;flex-wrap:wrap;gap:8px;margin:20px 0 28px}}nav a{{background:#fff;border:1px solid #d6d9d3;padding:8px 11px;border-radius:6px;text-decoration:none;font-size:14px}}article{{background:white;border:1px solid #d6d9d3;border-radius:12px;padding:20px;margin:24px 0;scroll-margin-top:16px}}.object-header{{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;flex-wrap:wrap}}.object-header p{{font-size:13px}}.sample-check{{color:#526056;font-size:12px;background:#f1f5f1;padding:6px 9px;border-radius:4px}}.sources{{display:flex;gap:20px;align-items:flex-end;flex-wrap:wrap;margin:12px 0 20px}}figure{{margin:0}}figcaption{{font-size:13px;color:#536058;margin-top:5px}}.original{{width:240px;height:190px;object-fit:contain;background:#efefed;border-radius:5px}}.input{{width:144px;height:144px;image-rendering:pixelated;border-radius:5px}}.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:separate;border-spacing:6px;min-width:760px;table-layout:fixed}}th{{text-align:left;vertical-align:middle;font-weight:600;font-size:13px}}th:first-child{{width:180px}}small{{display:block;color:#657067;font-weight:400;font-size:12px}}thead th:not(:first-child){{text-align:center}}tbody th{{padding-right:10px}}tbody tr:nth-child(3) th{{color:#146b58}}td{{padding:0}}.prediction{{width:100%;aspect-ratio:1;display:block;image-rendering:pixelated;border-radius:4px;background:#11131a}}footer{{font-size:13px;color:#555}}@media(max-width:600px){{main{{padding:18px 10px}}article{{padding:12px}}.weight{{flex:1;min-width:120px}}.original{{width:180px;height:150px}}.input{{width:116px;height:116px}}}}
details{{margin-top:22px;border-top:1px solid #d6d9d3;padding-top:14px}}summary{{cursor:pointer;font-size:16px;font-weight:600;color:#126b59}}details figure{{margin:10px 0 16px}}
</style></head><body><main><div class="intro"><h1>Novel views of internet objects</h1><p>{len(sources)} real, externally sourced photographs. Every output below was produced by the retained checkpoints, with a common assumed source camera of yaw 139° and pitch 35.26°.</p><div class="weights"><div class="weight"><strong>{parent_mb:.1f} MB</strong><span>Larger image-to-voxel model · 273M parameters, FP16 viewer export</span></div><span>+</span><div class="weight"><strong>{aux_mb:.1f} MB</strong><span>V3c tiny generator + spatial RGB adapter</span></div><span>=</span><div class="weight total"><strong>{parent_mb+aux_mb:.1f} MB</strong><span>Total local viewer weights</span></div></div><p>The larger model encodes the source image into a 32,768-value code and decodes a 64³ RGBA voxel field. V3c independently generates six candidate RGBA views. The spatial adapter projects those views into a 32³ volume and predicts a residual correction to the parent's voxels. The full viewer renders the corrected voxel field.</p><p>The checked-in public manifest currently uses the older {public_manifest['weight_bytes']/1e6:.1f} MB larger model alone. These comparisons use the locally accepted V3c route and experimental V7 checkpoints via PyTorch.</p><p>Photos are aspect-fitted onto the viewer's dark 64 × 64 canvas, with their photographic backgrounds retained. Six studio photographs also have a separately labeled, automatically isolated foreground comparison. We checked the exact prepared rasters against {training_count:,} cached training inputs and the source identifiers against {mesh_count:,} training mesh records. Physical object identity cannot be certified from these checks. Camera poses are assumptions, and the internet photos have no matching novel-view ground truth.</p></div><nav aria-label="Objects">{nav}</nav>{''.join(panels)}<footer><p>All source photographs are linked and credited. Predictions are actual model outputs, displayed at their native 64 × 64 resolution with pixel-preserving enlargement.</p></footer><script type="application/json" id="provenance">{source_meta}</script></main></body></html>'''
    report_path = Path(report_path)
    report_path.write_text(page)
    print(f"Wrote {report_path} ({report_path.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-directory", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUT / "internet-objects.html")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    main(args.source_directory, args.sources, args.output, args.device)
