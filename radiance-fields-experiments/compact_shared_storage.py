"""Measure shared-latent precision on matched image and voxel inputs."""

import argparse
from io import BytesIO
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch

from compact_latent import EXPERIMENT, load_compact
from compact_latent_progress import TASK, thumbnail
from novel_view import append, pipeline, write_json
from novel_view_fusion import evaluation_examples, view_score
from novel_view_quantize import encode_latent, decode_latent
from opacity_calibration import held_out_examples
from rolling_orbit import CAMERAS, fresh_examples, orbit_scores, source_image


def storage(latent,bits):
    if bits==16:
        packed=latent.half()
        restored=packed.float()
        arrays={'latent':packed.cpu().numpy()}
    else:
        packed,scale=encode_latent(latent.reshape(len(latent),-1,8,8),bits)
        restored=decode_latent(packed,scale,bits).reshape_as(latent)
        arrays={'latent':packed.cpu().numpy(),'scale':scale.cpu().numpy()}
    archive=BytesIO()
    np.savez_compressed(archive,**arrays)
    return restored,dict(raw=sum(array.nbytes for array in arrays.values()),compressed=archive.tell())


@torch.inference_mode()
def main(checkpoint,tag):
    compact=load_compact(checkpoint)
    cohorts={}
    keys=('iou','orbit_iou','orbit_rgb_mae','silhouette_iou','foreground_mae')
    for cohort,factory in (('held_out',held_out_examples),('fresh',fresh_examples)):
        records=[]
        for index,(group,name,target,rgb) in enumerate(evaluation_examples(cohort,factory)):
            field=target[None].cuda()
            observed=source_image(field,rgb,'cuda')
            candidates=(compact.image_code(observed),compact.encode(field))
            renders=[pipeline.render_field(field,*camera,side=40,steps=48,return_alpha=True) for camera in CAMERAS]
            novel_poses=pipeline.NOVEL[:4]
            target_views=[]
            for pose in novel_poses:
                color,alpha=pipeline.render_field(field,*pose,side=64,steps=48,return_alpha=True)
                target_views.append(torch.cat((color[0],alpha[0,...,None]),-1))
            truth=torch.stack(target_views)
            row={}
            for route,code in zip(('image','field'),candidates):
                images=[torch.cat([value[...,:3].flip(0) for value in truth],1)]
                result={}
                for bits in (16,8,4):
                    restored,sizes=storage(code,bits)
                    predicted=compact.reconstruct(restored,True)
                    views=compact.novel_views(restored,novel_poses)[0]
                    result[bits]=dict(**sizes,**orbit_scores(predicted,field,renders),**view_score(views,truth))
                    images.append(torch.cat([value[...,:3].flip(0) for value in views],1))
                if index==2:
                    path=EXPERIMENT/f'{tag}-{cohort}-{route}.webp'
                    Image.fromarray(pipeline.quantize(torch.cat(images,0)).cpu().numpy()).save(path,lossless=True)
                row[route]=result
            records.append(dict(group=group,name=name,routes=row))
        cohorts[cohort]=dict(rows=records,summary={
            route:{bits:{key:mean(row['routes'][route][bits][key] for row in records)
                         for key in ('raw','compressed',*keys)}
                   for bits in (16,8,4)}
            for route in ('image','field')})
    evidence=dict(checkpoint_sha256=pipeline.training.digest(checkpoint),
                  latent_values=compact.latent_size,cohorts=cohorts)
    write_json(EXPERIMENT/f'{tag}.json',evidence)
    append(dict(event='diagnostic',description=f'Shared-latent storage precision ({tag})',
                checkpoint_sha256=evidence['checkpoint_sha256'],
                evidence={cohort:value['summary'] for cohort,value in cohorts.items()}))

    rows=[]
    panels=[]
    for cohort,value in cohorts.items():
        for route,comparison in value['summary'].items():
            for bits,score in comparison.items():
                rows.append(f'<tr><th>{cohort} / {route}</th><td>{bits}</td><td>{score["raw"]:,.0f}</td><td>{score["compressed"]:,.0f}</td>'
                            f'<td>{score["iou"]:.2%}</td><td>{score["orbit_iou"]:.2%}</td><td>{score["silhouette_iou"]:.2%}</td></tr>')
            uri=thumbnail([EXPERIMENT/f'{tag}-{cohort}-{route}.webp'],340)
            panels.append(f'<figure style="max-width:340px"><img loading="lazy" style="width:100%" src="{uri}" alt="Shared-code precision comparison"><figcaption>{cohort} / {route} input. Target, FP16, INT8, INT4 from top to bottom.</figcaption></figure>')
    html=(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Shared latent storage</title>'
          f'<main style="max-width:960px;margin:auto;font:15px system-ui"><h1>Shared latent storage</h1>'
          f'<p>The same {compact.latent_size:,} shared latent values are stored in FP16, INT8, or INT4 before generating views and reconstructing voxels. Each integer scale covers 64 values. File sizes include NPZ compression and scale metadata.</p>'
          '<table><tr><th>Input</th><th>Bits</th><th>Raw bytes</th><th>Stored bytes</th><th>Voxel IoU</th><th>Orbit IoU</th><th>Novel silhouette IoU</th></tr>'
          +''.join(rows)+'</table><div style="display:flex;flex-wrap:wrap">'+''.join(panels)+'</div></main>')
    path=EXPERIMENT/f'{tag}.html'
    path.write_text(html)
    attachments=TASK/'file_attachments.txt'
    if str(path) not in attachments.read_text().splitlines():
        with attachments.open('a') as stream:
            stream.write(str(path)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('tag')
    args=parser.parse_args()
    torch.set_num_threads(2)
    main(args.checkpoint,args.tag)
