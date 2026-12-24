"""Measure the selected compact model with varied numbers of observed posed images."""

import argparse
from html import escape
from statistics import mean, median
from time import perf_counter

from PIL import Image
import torch

from compact_latent import EXPERIMENT, load_compact
from compact_latent_progress import TASK, thumbnail, write_html
from novel_view import append, pipeline, write_json
from novel_view_fusion import evaluation_examples, view_score
from opacity_calibration import held_out_examples
from rolling_orbit import CAMERAS, fresh_examples, orbit_scores, source_image

ANCHOR = pipeline.ISO
WIDE = (ANCHOR,(0,0),(90,0),(180,0),(270,0),(225,35))
NEAR = (ANCHOR,*[((ANCHOR[0]+yaw)%360,ANCHOR[1]) for yaw in (-60,-30,30,60)],
        (ANCHOR[0],min(90,ANCHOR[1]+25)))
ALL = (*WIDE,(45,35),(135,-25),(225,-25),(315,35),(45,-25),(315,-25))
CONFIGURATIONS = (
    ('One image', WIDE[:1]),
    ('Two images', (ANCHOR,(0,0))),
    ('Three images', WIDE[:3]),
    ('Six wide-spaced images', WIDE),
    ('Six nearby images', NEAR),
    ('Twelve wide-spaced images', ALL),
)


@torch.inference_mode()
def evaluate(stage):
    checkpoint=EXPERIMENT/f'stage-{stage}-inference.pt'
    model=load_compact(checkpoint)
    tag=f'source-count-stage-{stage}'
    results={}
    for cohort,factory in (('held_out',held_out_examples),('fresh',fresh_examples)):
        rows=[]
        for index,(group,name,target,rgb) in enumerate(evaluation_examples(cohort,factory)):
            field=target[None].cuda()
            observed=source_image(field,rgb,'cuda')
            required=set(camera for _,cameras in CONFIGURATIONS for camera in cameras)
            images={pose:pipeline.render_field(field,*pose,side=64) for pose in required if pose!=ANCHOR}
            images[ANCHOR]=observed
            references=[pipeline.render_field(field,*camera,side=40,steps=48,return_alpha=True) for camera in CAMERAS]
            test_cameras=model.candidate_cameras()
            truth=[]
            for camera in test_cameras:
                color,opacity=pipeline.render_field(field,*camera,side=64,steps=48,return_alpha=True)
                truth.append(torch.cat((color[0],opacity[0,...,None]),-1))
            truth=torch.stack(truth)
            predictions={}
            panels=[]
            if index==2:
                panels.extend((observed[0].flip(0),pipeline.render_field(field,*pipeline.NOVEL[0],side=64)[0].flip(0)))
            for label,cameras in CONFIGURATIONS:
                data=torch.stack([images[pose] for pose in cameras],1)
                latent=model.encode_images(data,cameras)
                assert latent.shape[-1]==model.latent_size
                output=model.reconstruct(latent,True,ANCHOR)
                scores=orbit_scores(output,field,references)
                novel=view_score(model.novel_views(latent,test_cameras)[0],truth)
                predictions[label]=dict(voxel=scores,novel=novel)
                if index==2:
                    panels.append(pipeline.render_field(output,*pipeline.NOVEL[0],side=64)[0].flip(0))
            if index==2:
                Image.fromarray(pipeline.quantize(torch.cat(panels,1)).cpu().numpy()).save(EXPERIMENT/f'{tag}-{cohort}-reconstruction.webp',lossless=True)
                observed_rows=[torch.cat([images[pose][0].flip(0) for pose in ALL[i:i+6]],1) for i in (0,6)]
                Image.fromarray(pipeline.quantize(torch.cat(observed_rows,0)).cpu().numpy()).save(EXPERIMENT/f'{tag}-{cohort}-sources.webp',lossless=True)
            rows.append(dict(group=group,name=name,variants=predictions))
        results[cohort]=dict(rows=rows,summary={
            label:{
                'voxel':{metric:mean(row['variants'][label]['voxel'][metric] for row in rows) for metric in ('iou','orbit_iou')},
                'novel':{metric:mean(row['variants'][label]['novel'][metric] for row in rows) for metric in ('silhouette_iou','foreground_mae')}
            } for label,_ in CONFIGURATIONS})
    timings={}
    for label,cameras in CONFIGURATIONS:
        data=torch.stack([images[pose] for pose in cameras],1)
        for _ in range(5):
            model.reconstruct(model.encode_images(data,cameras),True,ANCHOR)
        samples=[]
        for _ in range(15):
            torch.cuda.synchronize()
            start=perf_counter()
            model.reconstruct(model.encode_images(data,cameras),True,ANCHOR)
            torch.cuda.synchronize()
            samples.append((perf_counter()-start)*1000)
        timings[label]=median(samples)
    evidence=dict(checkpoint_sha256=pipeline.training.digest(checkpoint),
                  latent_values=model.latent_size,decoder_views=model.view_count,
                  configurations=CONFIGURATIONS,cohorts=results,
                  device=torch.cuda.get_device_name(),median_end_to_end_ms=timings)
    write_json(EXPERIMENT/f'{tag}.json',evidence)
    append(dict(event='diagnostic',description=f'Observed-image count and arrangement, compact stage {stage}',
                checkpoint_sha256=evidence['checkpoint_sha256'],
                evidence={c:v['summary'] for c,v in results.items()}))
    report(tag,evidence)


def report(tag,evidence):
    rows=[]
    for label,cameras in CONFIGURATIONS:
        cells=[]
        for cohort in ('held_out','fresh'):
            scores=evidence['cohorts'][cohort]['summary'][label]
            cells.extend(f'<td>{value:.2%}</td>' for value in (scores['voxel']['iou'],scores['voxel']['orbit_iou'],scores['novel']['silhouette_iou']))
        rows.append(f'<tr><th>{escape(label)}</th>{"".join(cells)}<td>{evidence["median_end_to_end_ms"][label]:.2f}</td></tr>')
    panels=[]
    for cohort in ('held_out','fresh'):
        label=cohort.replace('_',' ')
        for suffix,caption in (('sources','Twelve posed source renders used in the widest input configuration.'),
                               ('reconstruction','Input, target, then reconstructions in the order of the table.')):
            url=thumbnail([EXPERIMENT/f'{tag}-{cohort}-{suffix}.webp'],640)
            panels.append(f'<figure><img loading="lazy" style="width:100%" src="{url}" alt="Observed-source count comparison"><figcaption>{label}. {caption}</figcaption></figure>')
    html=(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Observed image count and camera arrangement</title>'
          '<main style="max-width:1050px;margin:auto;font:15px system-ui"><h1>Observed image count and camera arrangement</h1>'
          f'<p>All routes use one {evidence["latent_values"]:,}-value shared latent and {evidence["decoder_views"]} generated decoder views. '
          'Extra observed images are rendered from known target voxel fields at recorded camera poses. The scene and checkpoint stay matched.</p>'
          '<table><tr><th rowspan="2">Observed input</th><th colspan="3">Held-out</th><th colspan="3">Fresh</th><th rowspan="2">GPU ms</th></tr>'
          '<tr><th>Voxel IoU</th><th>Orbit IoU</th><th>Novel silhouette IoU</th><th>Voxel IoU</th><th>Orbit IoU</th><th>Novel silhouette IoU</th></tr>'
          +''.join(rows)+'</table><p>The median GPU timing includes encoding the observed images and decoding the voxel field with generated views on '
          f'{escape(evidence["device"])}.</p>'+''.join(panels)+'</main>')
    page=EXPERIMENT/f'{tag}.html'
    write_html(page,html)
    files=TASK/'file_attachments.txt'
    if str(page) not in files.read_text().splitlines():
        with files.open('a') as stream:stream.write(str(page)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',type=int)
    args=parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args.stage)
