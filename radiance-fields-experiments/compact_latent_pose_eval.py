"""Measure source-camera sensitivity on identical held-out voxel targets."""

import argparse
from html import escape
import json
from statistics import mean

from PIL import Image
import torch

from compact_latent import EXPERIMENT, load_compact
from novel_view import DATA, pipeline, write_json, append
from novel_view_fusion import evaluation_examples, view_score
from novel_view_visual_report import embedded
from opacity_calibration import held_out_examples
from rolling_orbit import CAMERAS, fresh_examples, orbit_scores

SOURCE_CAMERAS = ((0,0), (90,0), (180,0), (270,0), (0,35), (180,-25))


@torch.inference_mode()
def evaluate(stage,checkpoint=None,tag=None):
    checkpoint=checkpoint or EXPERIMENT/f'stage-{stage}-inference.pt'
    tag=tag or f'stage-{stage}'
    model=load_compact(checkpoint)
    result={}
    for cohort,factory in (('held_out',held_out_examples),('fresh',fresh_examples)):
        rows=[]
        for index,(group,name,value,_) in enumerate(evaluation_examples(cohort,factory)):
            field=value[None].cuda()
            references=[pipeline.render_field(field,*camera,side=40,steps=48,return_alpha=True) for camera in CAMERAS]
            targets=[]
            for camera in CAMERAS:
                rgb,alpha=pipeline.render_field(field,*camera,side=64,steps=48,return_alpha=True)
                targets.append(torch.cat((rgb[0],alpha[0,...,None]),-1))
            targets=torch.stack(targets)
            cameras=[]
            examples=[]
            for camera in SOURCE_CAMERAS:
                image=pipeline.render_field(field,*camera,side=64)
                rgb=pipeline.quantize(image)
                background=image.new_tensor(pipeline.BACKGROUND)
                image=torch.where((rgb==pipeline.quantize(background)).all(-1,keepdim=True),background,rgb.float()/255)
                latent=model.encode_images(image[:,None],[camera])
                reconstruction=model.reconstruct(latent,True,camera)
                views=model.novel_views(latent,CAMERAS)[0]
                cameras.append(dict(camera=camera,voxel=orbit_scores(reconstruction,field,references),views=view_score(views,targets)))
                if index==2:
                    predicted=pipeline.render_field(reconstruction,*CAMERAS[0],side=64)[0]
                    examples.append(torch.cat([v.flip(0) for v in (image[0],targets[0,...,:3],predicted,views[0,...,:3])],1))
            if examples:
                Image.fromarray(pipeline.quantize(torch.cat(examples,0)).cpu().numpy()).save(EXPERIMENT/f'{tag}-pose-grid-{cohort}.webp',lossless=True)
            rows.append(dict(group=group,name=name,cameras=cameras))
        summary=[]
        for index,camera in enumerate(SOURCE_CAMERAS):
            scores=[row['cameras'][index] for row in rows]
            summary.append(dict(camera=camera,voxel={key:mean(s['voxel'][key] for s in scores) for key in ('iou','orbit_iou','orbit_rgb_mae')},
                                views={key:mean(s['views'][key] for s in scores) for key in ('silhouette_iou','foreground_mae')}))
        result[cohort]=dict(rows=rows,summary=summary)
    write_json(EXPERIMENT/f'{tag}-pose-grid.json',dict(stage=stage,tag=tag,checkpoint_sha256=pipeline.training.digest(checkpoint),cameras=SOURCE_CAMERAS,cohorts=result))
    print(stage,{cohort:{key:mean(row['voxel'][key] for row in values['summary']) for key in ('iou','orbit_iou','orbit_rgb_mae')} for cohort,values in result.items()},flush=True)
    append(dict(event='diagnostic',description=f'Compact {tag} source-camera grid',status='Six posed single-image input cameras measured on identical cohorts',evidence={key:value['summary'] for key,value in result.items()}))


def attach(stage,reference=5):
    before=json.loads((EXPERIMENT/f'stage-{reference}-pose-grid.json').read_text())['cohorts']
    after=json.loads((EXPERIMENT/f'stage-{stage}-pose-grid.json').read_text())['cohorts']
    rows=[]
    for cohort in ('held_out','fresh'):
        for old,new in zip(before[cohort]['summary'],after[cohort]['summary'],strict=True):
            camera=new['camera']
            cells=''.join(f'<td>{old[group][key]:.2%} → {new[group][key]:.2%}</td>' for group,key in (('voxel','iou'),('voxel','orbit_iou'),('views','silhouette_iou'),('views','foreground_mae')))
            rows.append(f'<tr><td>{escape(cohort)}</td><td>{camera[0]}°, {camera[1]}°</td>{cells}</tr>')
    examples=[]
    for cohort in ('held_out','fresh'):
        for n in (reference,stage):
            path=EXPERIMENT/f'stage-{n}-pose-grid-{cohort}.webp'
            examples.append(f'<figure style="max-width:300px">{embedded(path,"Source camera comparison","width:100%;image-rendering:pixelated")}<figcaption>{cohort} · stage {n}. Rows: six observed camera poses. Columns: source image, target at fixed output camera, voxel-rendered prediction, direct novel-view prediction.</figcaption></figure>')
    block='<!-- compact-pose-grid-start --><section><h2>Source camera robustness</h2><p>Six observed input poses share the same output frame. Each source is a rendered view of the held-out voxel target, so the source cameras are known. Novel-view metrics use the same twelve fixed output cameras.</p><table><tr><th>Cohort</th><th>Input yaw, pitch</th><th>Voxel IoU</th><th>Orbit IoU</th><th>Novel silhouette IoU</th><th>Novel foreground error</th></tr>'+''.join(rows)+'</table><div style="display:flex;flex-wrap:wrap">'+''.join(examples)+'</div></section><!-- compact-pose-grid-end -->'
    for path in (EXPERIMENT/f'stage-{stage}-standard/index.html',DATA/'latest.html'):
        text=path.read_text()
        if path==DATA/'latest.html' and f'stage-{stage}-standard · Image' not in text: continue
        if '<!-- compact-pose-grid-start -->' not in text: path.write_text(text.replace('</main>',block+'</main>',1))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',type=int)
    parser.add_argument('action',choices=('evaluate','attach'))
    parser.add_argument('--reference',type=int,default=5)
    args=parser.parse_args();torch.set_num_threads(2)
    if args.action=='evaluate': evaluate(args.stage)
    else: attach(args.stage,args.reference)
