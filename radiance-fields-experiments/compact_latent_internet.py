"""Visual comparison of compact model checkpoints on previously sourced real photos."""

import argparse
from html import escape
import json
from math import ceil
from pathlib import Path

from PIL import Image, ImageOps
import numpy as np
import torch

from compact_latent import EXPERIMENT, load_compact, offset_cameras
from compact_latent_progress import TASK
from novel_view import BASELINE, pipeline
from novel_view_infer import load_accepted_pipeline
from novel_view_internet_report import image_tag, prepare_photo, prepare_foreground, rendered_image, render_voxels


def strip(images):
    width, height = images[0].size
    panel = Image.new('RGB', (width * 6, height * ceil(len(images)/6)))
    for index, image in enumerate(images):
        panel.paste(image, (index % 6 * width, index // 6 * height))
    return panel


@torch.inference_mode()
def main(stage, directory, device, reference=None, checkpoint=None):
    accepted_record=json.loads((BASELINE/'provenance.json').read_text()).get('compact_model',{})
    active=accepted_record.get('stage') if accepted_record.get('quality_accepted') else None
    reference=reference if reference is not None else (9 if stage>=10 else 3)
    stages=list(dict.fromkeys([reference,*([active] if active is not None else []),stage]))
    paths=[EXPERIMENT/'compact-inference.pt' if n==3 else EXPERIMENT/f'stage-{n}-inference.pt' for n in stages]
    if checkpoint is not None:
        paths[stages.index(stage)]=checkpoint
    tag=paths[stages.index(stage)].stem.removesuffix('-inference')
    models = [load_compact(path, device) for path in paths]
    accepted = load_accepted_pipeline(device)
    cameras = offset_cameras(pipeline.ISO)
    sources = json.loads((directory / 'sources.json').read_text())
    sections = []
    for entry in sources:
        with Image.open(directory / (entry['id'] + '.jpg')) as original:
            photo = ImageOps.exif_transpose(original).convert('RGB')
        thumb = photo.copy()
        thumb.thumbnail((360, 360), Image.Resampling.LANCZOS)
        prepared = prepare_photo(photo)
        variants = [('Photographic background', prepared)]
        if entry['id'] in ('vase', 'shoes', 'ship', 'bowl', 'mask', 'teapot'):
            variants.append(('Automatic foreground isolation', prepare_foreground(photo)))
        blocks = []
        for title, image in variants:
            source = torch.from_numpy(np.asarray(image)[::-1].copy()).to(device)[None].float()/255
            rows = [('Previous 630 MB viewer (V3c) · reconstructed voxels', render_voxels(accepted.image_field(source), cameras))]
            for n, model in zip(stages, models):
                latent = model.image_code(source)
                label=(f'Compact stage {n}' if n!=stage else tag.replace('stage-','Compact stage ',1).replace('-step-',' · step '))
                if n==active and not (n==stage and checkpoint is not None):
                    label+=' (active viewer)'
                rows.extend(((f'{label} · direct novel views', [rendered_image(value) for value in model.novel_views(latent, cameras)[0]]),
                             (f'{label} · reconstructed voxels', render_voxels(model.reconstruct(latent, True), cameras))))
                if n==stage and model.candidate_cameras()!=cameras:
                    own_cameras=model.candidate_cameras()
                    rows.append((f'{label} · {model.view_count} {model.view_layout} decoder views',
                                 [rendered_image(value) for value in model.novel_views(latent,own_cameras)[0]]))
                if n==stage and model.view_latent_detail:
                    rows.append((f'{label} · direct view codes only',render_voxels(model.reconstruct(latent,True,view_mode='latents'),cameras)))
            pictures = ''.join(f'<figure><figcaption>{escape(label)}</figcaption>{image_tag(strip(images), label, "strip")}</figure>' for label, images in rows)
            block = f'<h3>{escape(title)}</h3><div class="comparison"><figure><figcaption>Actual model input</figcaption>{image_tag(image, "Actual input", "input")}</figure><div class="views">{pictures}</div></div>'
            blocks.append(block if len(blocks)==0 else '<details><summary>Foreground isolation comparison</summary>'+block+'</details>')
        sections.append(f'<article><h2>{escape(entry["title"])}</h2><p><a href="{escape(entry["source"], quote=True)}">Source photograph</a> · {escape(entry["credit"])} · CC0</p>{image_tag(thumb, "Photograph", "photo")}{"".join(blocks)}</article>')
        print(entry['title'], 'complete', flush=True)
    provenance = json.dumps(dict(stage=stage, cameras=cameras, checkpoints=[dict(name=p.name, sha256=pipeline.training.digest(p), bytes=p.stat().st_size) for p in paths], sources=sources)).replace('</', '<\\/')
    html = f'''<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Compact novel views of real objects</title><style>
body{{background:#f2f3ef;color:#17231e;font:15px system-ui,sans-serif;margin:0}}main{{max-width:1050px;margin:auto;padding:24px}}h1{{font-size:34px;letter-spacing:-.03em}}p{{color:#45504a;line-height:1.5}}article{{margin:22px 0;padding:18px;border:1px solid #ccd5cd;background:white;border-radius:8px}}figure{{margin:7px 0}}figcaption{{font-size:14px;color:#34463e;margin-bottom:4px}}.photo{{width:200px;height:160px;object-fit:contain}}.input{{width:112px;image-rendering:pixelated}}.comparison{{display:grid;grid-template-columns:125px 1fr;gap:16px}}.views{{min-width:0}}.strip{{width:100%;max-width:660px;image-rendering:pixelated;display:block}}a{{color:#176147}}summary{{cursor:pointer;padding:12px 0}}@media(max-width:600px){{main{{padding:12px}}.comparison{{grid-template-columns:1fr}}}}
</style><main><h1>Compact novel views of real objects</h1><p>Compact stage {reference}, {tag} ({paths[stages.index(stage)].stat().st_size/1e6:.2f} MB) and V3c are shown on the same photographs and camera coordinates. The fixed comparison uses six equally spaced azimuths at each of two elevation offsets around the assumed source camera. Candidate camera layouts are labeled separately when shown. Direct novel-view images and voxel-rendered views are both shown. Where supported, the direct-view-code voxel route is also shown. The nine previously checked external photos have no matching ground-truth novel views; pose is assumed.</p><p>First row of each strip: yaw offsets 0°, 60°, 120°, 180°, 240°, 300° at −30° pitch offset. Second row: same yaw offsets at +30° pitch offset.</p>{''.join(sections)}<script type="application/json" id="provenance">{provenance}</script></main></html>'''
    path = EXPERIMENT / f'{tag}-internet-objects.html'
    path.write_text(html)
    attachments = TASK / 'file_attachments.txt'
    if str(path) not in attachments.read_text().splitlines():
        with attachments.open('a') as stream:
            stream.write(str(path)+'\n')
    print(path, path.stat().st_size, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=int)
    parser.add_argument('--source-directory', type=Path, default=Path('/tmp/novel-internet-objects'))
    parser.add_argument('--reference',type=int)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(2)
    main(args.stage, args.source_directory, args.device, args.reference, args.checkpoint)
