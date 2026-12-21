"""Final evaluation on procedural shapes and a source-audited unused local mesh."""
import argparse
import base64
import hashlib
from html import escape
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch
import trimesh

import trace_detail as trace
from radiance_cycle.data import object_specs
from radiance_cycle.mesh import load_object, normalized_object

pipeline=trace.pipeline
DATA=trace.DATA
ROOT=pipeline.training.ROOT
OUT=DATA/'daytime/fresh'
COLORS=[(217,42,51,255),(43,114,224,255),(241,180,36,255),(38,176,101,255),
        (170,55,191,255),(238,222,190,255)]


def colored(mesh,index):
    mesh.visual.vertex_colors=COLORS[index%len(COLORS)]
    return mesh


def box(size,position,index):
    mesh=trimesh.creation.box(extents=size)
    mesh.apply_translation(position)
    return colored(mesh,index)


def rod(a,b,radius,index):
    return colored(trimesh.creation.cylinder(radius=radius,segment=np.array([a,b]),sections=16),index)


def ball(position,radius,index):
    mesh=trimesh.creation.icosphere(subdivisions=2,radius=radius)
    mesh.apply_translation(position)
    return colored(mesh,index)


def object_from_parts(name,parts):
    mesh=trimesh.util.concatenate(parts)
    return normalized_object(dict(name=name),mesh,mesh.visual.vertex_colors.astype(np.float32)/255)


def fresh_objects():
    # The inherited base dataset lacks individual hashes in some rows. Resolve
    # its source paths explicitly as well as the hashes in the expanded index.
    corpus,_,dataset,_=pipeline.scenes.data.expanded_corpus()
    base_path=DATA/'95/runs/width164/dataset.pt'
    base=torch.load(base_path,weights_only=True,mmap=True,map_location='cpu')
    base_specs=object_specs(ROOT,base['extra_objects'],base.get('yaw_degrees'))
    known_hashes={row.get('source_sha256') for row in corpus.specs}
    known_hashes.update(spec.get('source_sha256') or hashlib.sha256(Path(spec['path']).read_bytes()).hexdigest() for spec in base_specs)
    known_paths={Path(spec['path']).resolve() for spec in base_specs}
    path=ROOT/'pages/3d_games_and_rendering_research/neural-lod/jobines/winter-player.glb'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest not in known_hashes and path.resolve() not in known_paths
    assert 'winter-player' not in {row.get('source_object',row['name']).casefold().replace(' ','-') for row in corpus.specs}
    objects=[load_object(dict(name='Winter player (unused local mesh)',path=path,upright=None))]
    objects.append(object_from_parts('Seven-step colored staircase',[box((1.0-.09*i,.19,.65),(.09*i,.16*i,0),i) for i in range(7)]))
    objects.append(object_from_parts('Triangular arch',[rod((-0.8,-.7,0),(0,.8,0),.12,0),
                                rod((0,.8,0),(.8,-.7,0),.12,1),rod((-.8,-.7,0),(.8,-.7,0),.09,2)]))
    objects.append(object_from_parts('Helical beads',[ball((.42*np.cos(i*.8),.11*i,.42*np.sin(i*.8)),.14,i) for i in range(12)]))
    objects.append(object_from_parts('Bent multicolor pipe',[rod((-.7,-.5,0),(-.3,.4,0),.13,0),
                                rod((-.3,.4,0),(.5,.4,.3),.13,1),rod((.5,.4,.3),(.75,-.2,.65),.13,2),
                                ball((-.3,.4,0),.13,3),ball((.5,.4,.3),.13,4)]))
    edges=[]
    for axis in range(3):
        others=[n for n in range(3) if n!=axis]
        for a in (-.65,.65):
            for b in (-.65,.65):
                x=[0.,0.,0.];y=[0.,0.,0.]
                x[axis]=-.65;y[axis]=.65
                x[others[0]]=y[others[0]]=a;x[others[1]]=y[others[1]]=b
                edges.append(rod(x,y,.055,len(edges)))
    edges.append(rod((-.65,-.65,-.65),(.65,.65,.65),.055,2))
    objects.append(object_from_parts('Open colored lattice',edges))
    objects.append(object_from_parts('Asymmetric desk lamp',[box((.65,.17,.5),(0,-.7,0),0),
                                rod((0,-.65,0),(.2,.18,0),.08,1),rod((.2,.18,0),(.65,.5,0),.07,2),
                                box((.42,.28,.45),(.73,.42,0),3),ball((.73,.24,0),.1,4)]))
    wheel=[]
    points=[(.64*np.cos(a),.64*np.sin(a),0) for a in np.linspace(0,2*np.pi,17)]
    for i,(a,b) in enumerate(zip(points[:-1],points[1:])):
        wheel.append(rod(a,b,.075,i))
    for i,a in enumerate(np.linspace(0,2*np.pi,6,endpoint=False)):
        wheel.append(rod((0,0,0),(.64*np.cos(a),.64*np.sin(a),0),.045,i))
    wheel.append(ball((0,0,0),.145,3))
    objects.append(object_from_parts('Colored spoke wheel',wheel))
    return objects,dict(dataset_sha256=pipeline.training.digest(dataset),real_mesh=str(path.relative_to(ROOT)),
                        mesh_sha256=digest,base_source_count=len(base_specs),
                        checked_hashes=len(known_hashes),procedural_count=len(objects)-1)


def encode_image(rgb):
    pixels=pipeline.quantize(rgb).flip(0).cpu().numpy()
    buffer=__import__('io').BytesIO()
    Image.fromarray(pixels).save(buffer,format='WEBP',lossless=True,exact=True)
    return 'data:image/webp;base64,'+base64.b64encode(buffer.getvalue()).decode('ascii')


@torch.inference_mode()
def main(numbers):
    OUT.mkdir(exist_ok=True)
    objects,audit=fresh_objects()
    examples=[]
    for obj in objects:
        target=pipeline.surface_field(obj,64,samples=640000,seed=731565)[None].cuda()
        rgb,_=pipeline.target_images(obj,64,(pipeline.ISO,))
        _,masks=pipeline.target_images(obj,64,pipeline.NOVEL)
        examples.append((obj['spec']['name'],target,rgb.cuda(),masks.cuda()))
    result=dict(audit=audit,models={})
    views={}
    iou=trace.import_module('000118').iou
    for number in numbers:
        model=trace.load_model(number)
        metrics=[]
        for index,(name,target,rgb,masks) in enumerate(examples):
            bg=rgb.new_tensor(pipeline.BACKGROUND);pixels=pipeline.quantize(rgb)
            source=torch.where((pixels==pipeline.quantize(bg)).all(-1,keepdim=True),bg,pixels.float()/255)
            outputs={'Field':model.decode(model.encode(target)),'Image':model.decode(model.image_code(source))}
            alpha=target[...,3]
            row=dict(name=name)
            for route,value in outputs.items():
                silhouettes=[]
                for camera,mask in zip(pipeline.NOVEL,masks,strict=True):
                    _,opacity=pipeline.render_field(value,*camera,side=64,return_alpha=True)
                    silhouettes.append(float(iou(opacity>=.5,mask>=.5)[0]))
                row[route]=dict(voxel_iou=float(iou(value[...,3]>=.5,alpha>=.5)[0]),
                                silhouette_iou=mean(silhouettes),
                                rgb_mae=float(((value[...,:3]-target[...,:3]).abs().mean(-1)*alpha).sum()/alpha.sum()))
            metrics.append(row)
            if number==numbers[0]:
                views[f'{index}-input']=encode_image(rgb[0])
                views[f'{index}-target']=encode_image(pipeline.render_field(target,*pipeline.ISO,side=128)[0])
            for route,value in outputs.items():
                views[f'{index}-{number}-{route}']=encode_image(pipeline.render_field(value,*pipeline.ISO,side=128)[0])
        result['models'][str(number)]=metrics
        print(number,[(route,mean(x[route]['voxel_iou'] for x in metrics)) for route in ('Field','Image')],flush=True)
        del model;torch.cuda.empty_cache()
        (OUT/'scores.json').write_text(json.dumps(result,indent=2))
        rows=[]
        for n,items in result['models'].items():
            values=[mean(x[r][k] for x in items) for r in ('Field','Image') for k in ('voxel_iou','silhouette_iou','rgb_mae')]
            rows.append(f'<tr><th>{n}</th>'+''.join(f'<td>{v:.2%}</td>' for v in values)+'</tr>')
        gallery=[]
        for index,(name,_,_,_) in enumerate(examples):
            gallery.append(f'<h3>{escape(name)}</h3><table><tr><th>RGB input</th><th>Voxel target</th></tr><tr><td><img src="{views[f"{index}-input"]}"></td><td><img src="{views[f"{index}-target"]}"></td></tr></table><table><tr><th>Model</th><th>Image → voxel</th><th>Voxel → voxel</th></tr>')
            for n in result['models']:
                gallery.append(f'<tr><th>{n}</th><td><img src="{views[f"{index}-{n}-Image"]}"></td><td><img src="{views[f"{index}-{n}-Field"]}"></td></tr>')
            gallery.append('</table>')
        (OUT/'index.html').write_text(f'''<!doctype html><meta charset="utf-8"><title>Fresh validation</title><style>body{{background:#f1f1f1}}main{{max-width:1024px;margin:auto}}table{{width:100%;table-layout:fixed;border-collapse:collapse}}td,th{{text-align:left;padding:.35rem;border-bottom:1px solid #ccc}}img{{width:100%;display:block}}</style><main><h1>Fresh validation after the daytime experiments</h1><p><a href="../index.html">Daytime results</a> · <a href="scores.json">Scores and source audit</a> · <a href="../../../daytime_fresh.py">Evaluation script</a></p>
<p>One previously unused local mesh and seven newly constructed procedural meshes. The real mesh's content hash and base source paths were checked against the training corpus. This is a small, deliberately different validation cohort; it was not used to select the day's models. Procedural geometry may be outside the training distribution.</p><table><tr><th>Model</th><th>Voxel IoU</th><th>Voxel silhouette</th><th>Voxel RGB error</th><th>Image IoU</th><th>Image silhouette</th><th>Image RGB error</th></tr>{''.join(rows)}</table>{''.join(gallery)}</main>''')
    

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('numbers',type=int,nargs='+')
    main(p.parse_args().numbers)
