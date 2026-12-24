"""Inspect the learned RGB and view-code weights on matched compact inputs."""

import argparse
from html import escape
import json
from statistics import mean

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from architecture_122 import colorize
from compact_latent import EXPERIMENT, load_compact
from compact_latent_progress import write_html
from novel_view import DATA, pipeline, write_json
from novel_view_fusion import evaluation_examples
from novel_view_visual_report import embedded
from opacity_calibration import held_out_examples
from rolling_orbit import fresh_examples, source_image


@torch.inference_mode()
def analyze(stage):
    path=EXPERIMENT/f'stage-{stage}-inference.pt'
    model=load_compact(path)
    if not model.gated_views:
        raise ValueError('Choose a checkpoint with learned RGB/code gates')
    gates=None

    def capture(_module,_inputs,logits):
        nonlocal gates
        gates=2*logits.float().sigmoid()

    scores={}
    with model.view_gate.register_forward_hook(capture):
        for cohort,factory in (('held_out',held_out_examples),('fresh',fresh_examples)):
            records=[]
            for index,(group,name,target,rgb) in enumerate(evaluation_examples(cohort,factory)):
                field=target[None].cuda()
                observed=source_image(field,rgb,'cuda')
                cameras=(pipeline.ISO,(0,0),(90,0),(180,0),(270,0),(225,35))
                images=torch.stack([observed]+[pipeline.render_field(field,*camera,side=64) for camera in cameras[1:]],1)
                occupied=F.max_pool3d(field[...,3].unsqueeze(1),4,4)[0,0]>.5
                entries={}
                for route,code in (('one image',model.image_code(observed)),('six images',model.encode_images(images,cameras))):
                    model.reconstruct(code,True)
                    if gates is None:
                        raise RuntimeError('The learned fusion gate did not execute')
                    entries[route]={
                        label:{'occupied':float(gates[0,i][occupied].mean()),
                               'background':float(gates[0,i][~occupied].mean())}
                        for i,label in enumerate(('RGB','view codes'))}
                    if index==2:
                        # Each 16³ gate volume is shown as three orthographic mean
                        # projections, with a common 0–2 color scale centered on 1.
                        by_axis=[[(value-1).mean(dim=axis).cpu().numpy() for axis in range(3)] for value in gates[0]]
                        pixels=np.concatenate([np.concatenate([colorize(view,1) for view in row],axis=1)
                                               for row in by_axis],axis=0)
                        sample=Image.fromarray(pixels).resize((384,256),Image.Resampling.NEAREST)
                        sample.save(EXPERIMENT/f'stage-{stage}-gates-{cohort}-{route.replace(" ","-")}.webp',lossless=True)
                records.append(dict(group=group,name=name,routes=entries))
            summary={route:{branch:{area:mean(row['routes'][route][branch][area] for row in records)
                                    for area in ('occupied','background')}
                            for branch in ('RGB','view codes')}
                     for route in ('one image','six images')}
            scores[cohort]=dict(summary=summary,rows=records)
    write_json(EXPERIMENT/f'stage-{stage}-fusion-gates.json',
               dict(checkpoint_sha256=pipeline.training.digest(path),cohorts=scores))
    report(stage,scores)


def report(stage,scores):
    rows=[]
    figures=[]
    for cohort,record in scores.items():
        for route,branches in record['summary'].items():
            for label,value in branches.items():
                rows.append(f'<tr><th>{escape(cohort)}</th><td>{escape(route)}</td><td>{escape(label)}</td>'
                            f'<td>{value["occupied"]:.3f}</td><td>{value["background"]:.3f}</td></tr>')
            path=EXPERIMENT/f'stage-{stage}-gates-{cohort}-{route.replace(" ","-")}.webp'
            figures.append(f'<figure style="width:330px;max-width:100%">{embedded(path,"Learned gates on a common scale","width:100%")}'
                           f'<figcaption>{escape(cohort)} / {escape(route)}. RGB on the top row, view codes below. Three spatial axes.</figcaption></figure>')
    section=('<!-- compact-fusion-gates-start --><section><h2>Learned view-fusion weights</h2>'
             '<p>Each 16³ cell learns independent RGB and direct-view-code residual weights between 0 and 2. '
             'A weight of 1 matches the original additive decoder. Blue corresponds to lower weight and red to higher weight. '
             'Occupied cells contain at least one occupied target voxel within their 4³ patch.</p>'
             '<table><tr><th>Cohort</th><th>Input route</th><th>Branch</th><th>Occupied mean</th><th>Empty mean</th></tr>'
             +''.join(rows)+'</table><div style="display:flex;flex-wrap:wrap">'+''.join(figures)
             +'</div></section><!-- compact-fusion-gates-end -->')
    for path in (EXPERIMENT/f'stage-{stage}-standard/index.html',DATA/'latest.html'):
        content=path.read_text()
        if path==DATA/'latest.html' and f'stage-{stage}-standard · Image' not in content:
            continue
        if '<!-- compact-fusion-gates-start -->' not in content:
            write_html(path,content.replace('</main>',section+'</main>',1))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',type=int)
    args=parser.parse_args()
    torch.set_num_threads(2)
    analyze(args.stage)
