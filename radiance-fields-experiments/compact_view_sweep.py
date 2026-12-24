"""Matched-scene view routing and camera-layout ablations for compact checkpoints."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from compact_latent import EXPERIMENT, load_compact, offset_cameras
from compact_latent_progress import TASK, thumbnail, write_html
from novel_view import pipeline, write_json, append
from novel_view_fusion import evaluation_examples
from opacity_calibration import held_out_examples
from rolling_orbit import CAMERAS, fresh_examples, orbit_scores, source_image

VARIANTS = (
    ('No generated views', 0, 'rings', 'both'),
    ('4 views, staggered', 4, 'staggered', 'both'),
    ('6 views, orbit', 6, 'orbit', 'both'),
    ('6 views, fill observed gaps', 6, 'coverage', 'both'),
    ('6 views, near the source', 6, 'near', 'both'),
    ('8 views, staggered', 8, 'staggered', 'both'),
    ('12 views, two rings', 12, 'rings', 'both'),
    ('12 views, staggered', 12, 'staggered', 'both'),
    ('12 views, alternate RGB and codes', 12, 'rings', 'split'),
    ('12 view codes', 12, 'rings', 'latents'),
    ('18 views, two rings', 18, 'rings', 'both'),
    ('24 views, two rings', 24, 'rings', 'both'),
)


def camera_layout(observed,count,layout):
    anchor=observed[0]
    if layout!='coverage':
        return offset_cameras(anchor,count,layout)

    def directions(cameras):
        yaw,pitch=np.deg2rad(np.asarray(cameras)).T
        return np.stack((np.cos(pitch)*np.cos(yaw),np.cos(pitch)*np.sin(yaw),np.sin(pitch)),axis=-1)

    pool=offset_cameras(anchor,24,'staggered')
    candidates=directions(pool)
    nearest=(candidates@directions(observed).T).max(1)
    selected=[]
    for _ in range(count):
        index=int(nearest.argmin())
        selected.append(pool[index])
        nearest=np.maximum(nearest,candidates@candidates[index])
        nearest[index]=np.inf
    return tuple(selected)


def reconstruct(model, latent, count, layout, route, observed=(pipeline.ISO,)):
    if count == 0:
        return model.decode(latent)
    cameras = camera_layout(observed,count,layout)
    codes = model.novel_view_codes(latent, cameras)
    if route == 'split':
        image_cameras = cameras[::2]
        latent_cameras = cameras[1::2]
        return model.decode(latent, model.render_view_codes(codes[:, ::2]), image_cameras,
                            codes[:, 1::2], latent_cameras)
    return model.decode_cached_views(latent, codes, cameras, route)


@torch.inference_mode()
def evaluate(checkpoint, tag):
    model = load_compact(checkpoint)
    scores = {}
    novel_examples=[]
    for cohort, factory in (('held_out', held_out_examples), ('fresh', fresh_examples)):
        rows = []
        for index, (group, name, target, rgb) in enumerate(evaluation_examples(cohort, factory)):
            field = target[None].cuda()
            observed = source_image(field, rgb, 'cuda')
            extra = ((0,0), (90,0), (180,0), (270,0), (225,35))
            sources = torch.stack([observed, *[pipeline.render_field(field, *camera, side=64) for camera in extra]], 1)
            codes = (model.image_code(observed), model.encode_images(sources, (pipeline.ISO,*extra)))
            references = [pipeline.render_field(field, *camera, side=40, steps=48, return_alpha=True) for camera in CAMERAS]
            scene = {}
            if index == 2 and cohort == 'fresh':
                for count, layout in ((6,'orbit'),(12,'rings'),(12,'staggered'),(18,'rings')):
                    poses=offset_cameras(pipeline.ISO,count,layout)
                    truth=[pipeline.render_field(field,*camera,side=64)[0].flip(0) for camera in poses]
                    generated=[image[...,:3].flip(0) for image in model.novel_views(codes[0],poses)[0]]
                    strips=[torch.cat(row[start:start+6],1) for start in range(0,count,6) for row in (truth,generated)]
                    file=f'{tag}-novel-{count}-{layout}.webp'
                    Image.fromarray(pipeline.quantize(torch.cat(strips,0)).cpu().numpy()).save(EXPERIMENT/file,lossless=True)
                    novel_examples.append((f'Fresh object · {count} views, {layout}. Each pair of rows shows target above generated novel views.',file))
            for route, latent, input_cameras in zip(('one image', 'six images'), codes, ((pipeline.ISO,),(pipeline.ISO,*extra))):
                measurements = {}
                panels = []
                if index == 2:
                    panels.append(pipeline.render_field(field,*pipeline.NOVEL[0],side=64)[0].flip(0))
                for label, count, layout, variant in VARIANTS:
                    output = reconstruct(model, latent, count, layout, variant, input_cameras)
                    measurements[label] = orbit_scores(output, field, references)
                    if index == 2:
                        panels.append(pipeline.render_field(output,*pipeline.NOVEL[0],side=64)[0].flip(0))
                scene[route] = measurements
                if index == 2:
                    mosaic = torch.cat(panels, 1)
                    Image.fromarray(pipeline.quantize(mosaic).cpu().numpy()).save(
                        EXPERIMENT/f'{tag}-{cohort}-{route.replace(" ", "-")}.webp', lossless=True)
            rows.append(dict(group=group, name=name, routes=scene))
        scores[cohort] = dict(rows=rows, summary={
            route: {label: {metric: mean(row['routes'][route][label][metric] for row in rows)
                            for metric in ('iou', 'orbit_iou', 'orbit_rgb_mae')}
                    for label, *_ in VARIANTS}
            for route in ('one image', 'six images')})
        print(cohort, len(rows), flush=True)
    timings = {}
    for label, count, layout, variant in VARIANTS:
        for _ in range(3):
            reconstruct(model, codes[0], count, layout, variant)
        samples = []
        for _ in range(10):
            torch.cuda.synchronize()
            start = perf_counter()
            reconstruct(model, codes[0], count, layout, variant)
            torch.cuda.synchronize()
            samples.append((perf_counter()-start)*1000)
        timings[label] = median(samples)
    evidence = dict(checkpoint_sha256=pipeline.training.digest(checkpoint), latent_values=model.latent_size,
                    variants=VARIANTS, cohorts=scores, median_ms=timings, novel_examples=novel_examples)
    write_json(EXPERIMENT/f'{tag}.json', evidence)
    append(dict(event='diagnostic', description=f'Compact view count and fusion sweep ({tag})',
                checkpoint_sha256=evidence['checkpoint_sha256'], status='Matched input and voxel evaluation',
                evidence={cohort: values['summary'] for cohort, values in scores.items()}))
    return evidence



def paired_summary(measurements):
    reference=measurements.get('reference','12 views, two rings')
    variants=[row[0] for row in measurements['variants']]
    if reference not in variants:
        return ''
    rng=np.random.default_rng(407)
    rows=[]
    for label in variants:
        if label==reference:
            continue
        cells=[]
        for cohort in ('held_out','fresh'):
            scenes=measurements['cohorts'][cohort]['rows']
            samples=rng.integers(0,len(scenes),size=(2000,len(scenes)))
            for route in ('one image','six images'):
                difference=np.asarray([scene['routes'][route][label]['iou']-scene['routes'][route][reference]['iou']
                                       for scene in scenes])*100
                low,high=np.quantile(difference[samples].mean(axis=1),[.025,.975])
                cells.append(f'<td>{difference.mean():+.2f} [{low:+.2f}, {high:+.2f}]</td>')
        rows.append(f'<tr><th>{label}</th>{"".join(cells)}</tr>')
    return (f'<details><summary>Paired change versus {reference}</summary>'
            '<p>Voxel IoU changes in percentage points. The brackets show a 95% paired bootstrap interval over scenes.</p>'
            '<div class="scroll"><table><tr><th>Configuration</th><th>Held-out, one</th><th>Held-out, six</th><th>Fresh, one</th><th>Fresh, six</th></tr>'
            +''.join(rows)+'</table></div></details>')

def report(tag, measurements):
    labels = [label for label, *_ in measurements['variants']]
    rows = []
    for label in labels:
        cells = []
        for cohort in ('held_out', 'fresh'):
            for route in ('one image', 'six images'):
                row = measurements['cohorts'][cohort]['summary'][route][label]
                cells.append(f'<td>{row["iou"]:.2%} / {row["orbit_iou"]:.2%}</td>')
        rows.append(f'<tr><th>{label}</th>{"".join(cells)}<td>{measurements["median_ms"][label]:.2f}</td></tr>')
    panels = []
    for cohort in ('held_out', 'fresh'):
        for route in ('one-image', 'six-images'):
            uri = thumbnail([EXPERIMENT/f'{tag}-{cohort}-{route}.webp'], 704)
            panels.append(f'<figure><img loading="lazy" src="{uri}" style="width:100%" alt="{cohort} {route} reconstruction comparison"><figcaption>{cohort}, {route}. Target followed by the table order.</figcaption></figure>')
    title=measurements.get('title','View organization sweep')
    context=measurements.get('context','Identical checkpoints, observed poses and evaluation scenes. The split route projects RGB for alternate cameras and codes for the other cameras.')
    for label,path in measurements.get('novel_examples',[]):
        uri=thumbnail([EXPERIMENT/path],704)
        panels.append(f'<figure><img loading="lazy" src="{uri}" style="width:100%" alt="Novel view layout comparison"><figcaption>{label}</figcaption></figure>')
    block = (f'<section><h2>{title} · {measurements["latent_values"]:,} latent values</h2>'
             f'<p>{context} Each cell shows voxel IoU and orbit IoU.</p>'
             '<div class="scroll"><table><tr><th>Configuration</th><th>Held-out, one</th><th>Held-out, six</th><th>Fresh, one</th><th>Fresh, six</th><th>GPU ms</th></tr>'
             + ''.join(rows) + '</table></div>' + paired_summary(measurements) + ''.join(panels)
             + '<p>Latency is measured on the same device during this sweep. Concurrent GPU work can affect absolute timing.</p></section>')
    page=EXPERIMENT/f'{tag}.html'
    write_html(page,'<!doctype html><html lang="en"><meta charset="utf-8"><title>View organization sweep</title><main style="max-width:960px;margin:auto;font:15px system-ui">'+block+'</main>')
    files=TASK/'file_attachments.txt'
    if str(page) not in files.read_text().splitlines():
        with files.open('a') as stream:
            stream.write(str(page)+'\n')
    update=TASK/'update.html'
    content=update.read_text()
    marker=f'<!-- {tag} -->'
    closing=f'<!-- end {tag} -->'
    section=marker+block+closing
    if closing in content:
        start=content.index(marker)
        end=content.index(closing)+len(closing)
        write_html(update,content[:start]+section+content[end:])
    elif marker in content:
        start=content.index(marker)
        end=content.index('</section>',start)+len('</section>')
        write_html(update,content[:start]+section+content[end:])
    else:
        write_html(update,content.replace('</main>',section+'</main>',1))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('tag')
    args=parser.parse_args()
    torch.set_num_threads(2)
    report(args.tag,evaluate(args.checkpoint,args.tag))
