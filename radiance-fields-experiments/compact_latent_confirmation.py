"""Evaluate selected checkpoints on a separate procedural confirmation set."""

import argparse
from html import escape
from statistics import mean

import numpy as np
from PIL import Image
import torch

from compact_latent import EXPERIMENT, load_compact
from compact_latent_progress import TASK, thumbnail, write_html
from daytime_fresh import ball, box, object_from_parts, rod
from novel_view import append, pipeline, write_json
from novel_view_fusion import view_score
from rolling_orbit import CAMERAS, orbit_scores, source_image

SEED = 834219
VIEWS = ((15,25),(105,10),(195,30),(285,-15))
SOURCES = (pipeline.ISO,(45,15),(245,10))
ROUTES = ('one image','three images','voxel input')


def objects():
    rng=np.random.default_rng(SEED)
    for index in range(12):
        if index%3==0:
            name=f'Offset frame {index//3+1}'
            points=rng.uniform(.45,.83,size=(4,3))*np.array([[-1,-1,1],[-1,1,-1],[1,1,-1],[1,-1,1]])
            parts=[rod(a,b,rng.uniform(.07,.13),n) for n,(a,b) in enumerate(zip(points,np.roll(points,1,axis=0)))]
            parts.append(rod(points[1],points[3],.08,4))
        elif index%3==1:
            name=f'Forked sculpture {index//3+1}'
            center=rng.uniform(-.2,.2,size=3)
            tips=rng.uniform(.35,.82,size=(3,3))*np.array([[-1,1,-1],[1,1,1],[1,-1,-1]])
            parts=[rod(center,tip,rng.uniform(.08,.14),n) for n,tip in enumerate(tips)]
            parts.extend(ball(tip,rng.uniform(.12,.23),n+3) for n,tip in enumerate(tips))
            parts.append(box((.24,.24,.24),center,6))
        else:
            name=f'Cantilever assembly {index//3+1}'
            base=rng.uniform(.4,.75,size=3)
            parts=[box((base[0],.16,base[2]),(0,-.67,0),0)]
            column=rng.uniform(-.2,.2)
            parts.append(box((.2,1.25,.17),(column,0,0),1))
            for n,height in enumerate((-.35,.05,.42),2):
                reach=rng.uniform(.35,.8)*(-1 if n%2==0 else 1)
                parts.append(box((abs(reach),.14,rng.uniform(.24,.62)),(column+reach/2,height,0),n))
        yield name,object_from_parts(name,parts)


def strip(images):
    return torch.cat([image[...,:3].flip(0) for image in images],1)


@torch.inference_mode()
def confirmation(stages,tag):
    paths=[EXPERIMENT/f'stage-{stage}-inference.pt' for stage in stages]
    models=[load_compact(path) for path in paths]
    rows=[]
    for index,(name,obj) in enumerate(objects()):
        field=pipeline.surface_field(obj,64,samples=480000,seed=SEED+index)[None].cuda()
        observed=source_image(field,pipeline.target_images(obj,64,(pipeline.ISO,))[0][0],'cuda')
        extra=[pipeline.render_field(field,*camera,side=64) for camera in SOURCES[1:]]
        images=torch.stack([observed,*extra],1)
        orbit=[pipeline.render_field(field,*camera,side=40,steps=48,return_alpha=True) for camera in CAMERAS]
        target=[]
        for camera in VIEWS:
            rgb,opacity=pipeline.render_field(field,*camera,side=64,steps=48,return_alpha=True)
            target.append(torch.cat((rgb[0],opacity[0,...,None]),-1))
        truth=torch.stack(target)
        panel=[strip(truth)]
        scene={}
        for stage,model in zip(stages,models):
            codes=(model.image_code(observed),model.encode_images(images,SOURCES),model.encode(field))
            scores={}
            for route,latent in zip(ROUTES,codes):
                reconstructed=model.reconstruct(latent,True)
                novel=model.novel_views(latent,VIEWS)[0]
                scores[route]=dict(voxel=orbit_scores(reconstructed,field,orbit),novel=view_score(novel,truth))
                if index<3 and route=='one image':
                    panel.append(strip(novel))
            scene[stage]=scores
        name_stub=None
        if index<3:
            name_stub=f'{tag}-{index}.webp'
            Image.fromarray(pipeline.quantize(torch.cat(panel,0)).cpu().numpy()).save(EXPERIMENT/name_stub,lossless=True)
        rows.append(dict(name=name,model=scene,comparison=name_stub))
    metrics={'voxel':('iou','orbit_iou','orbit_rgb_mae'),'novel':('silhouette_iou','foreground_mae')}
    summaries={stage:{route:{kind:{metric:mean(row['model'][stage][route][kind][metric] for row in rows)
                                  for metric in group}
                             for kind,group in metrics.items()}
                       for route in ROUTES}
               for stage in stages}
    record=dict(seed=SEED,source_cameras=SOURCES,novel_cameras=VIEWS,
                checkpoints=[dict(stage=stage,sha256=pipeline.training.digest(path),latent_values=model.latent_size)
                             for stage,path,model in zip(stages,paths,models)],
                summaries=summaries,rows=rows)
    write_json(EXPERIMENT/f'{tag}.json',record)
    append(dict(event='diagnostic',description='Independent procedural compact-latent confirmation',evidence=summaries))
    report(stages,tag,record)


def report(stages,tag,record):
    table=[]
    for checkpoint in record['checkpoints']:
        stage=checkpoint['stage']
        for route,metrics in record['summaries'][stage].items():
            table.append(f'<tr><th>{stage}</th><td>{checkpoint["latent_values"]:,}</td><td>{escape(route)}</td>'
                         f'<td>{metrics["voxel"]["iou"]:.2%}</td><td>{metrics["voxel"]["orbit_iou"]:.2%}</td>'
                         f'<td>{metrics["novel"]["silhouette_iou"]:.2%}</td><td>{metrics["novel"]["foreground_mae"]:.2%}</td></tr>')
    figures=[]
    for scene in record['rows']:
        if scene['comparison']:
            uri=thumbnail([EXPERIMENT/scene['comparison']],500)
            label=', '.join(f'stage {n}' for n in stages)
            figures.append(f'<figure><img loading="lazy" src="{uri}" style="width:100%" alt="Target and novel views">'
                           f'<figcaption>{escape(scene["name"])}. Target first, then {label} from the same single image.</figcaption></figure>')
    path=EXPERIMENT/f'{tag}.html'
    html=('<!doctype html><html lang="en"><meta charset="utf-8"><title>Independent geometry confirmation</title>'
          '<main style="max-width:980px;margin:auto;font:15px system-ui"><h1>Independent geometry confirmation</h1>'
          '<p>Twelve newly generated shapes evaluated after checkpoint selection. The standard held-out and fresh cohorts were used for the earlier experiment comparisons. '
          'All models see the same posed inputs and are scored at common output cameras.</p>'
          '<table><tr><th>Stage</th><th>Latent values</th><th>Input</th><th>Voxel IoU</th><th>Orbit IoU</th>'
          '<th>Novel silhouette IoU</th><th>Novel RGB error</th></tr>'+''.join(table)
          +'</table><div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr))">'+''.join(figures)+'</div></main>')
    write_html(path,html)
    files=TASK/'file_attachments.txt'
    if str(path) not in files.read_text().splitlines():
        with files.open('a') as stream:
            stream.write(str(path)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stages',nargs='+',type=int)
    parser.add_argument('--tag',default='compact-confirmation')
    args=parser.parse_args()
    torch.set_num_threads(2)
    confirmation(args.stages,args.tag)
