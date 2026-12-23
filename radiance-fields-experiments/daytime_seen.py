"""Matched training-scene evaluation for daytime latent candidates."""
import base64
from html import escape
import io
import json
from pathlib import Path
from statistics import mean

from PIL import Image
import torch

import seen_comparison
import trace_detail

DATA=trace_detail.DATA
OUT=DATA/'daytime/seen'
pipeline=trace_detail.pipeline


def save_image(rgb,path):
    Image.fromarray(pipeline.quantize(rgb).flip(0).cpu().numpy()).save(path,lossless=True,exact=True)


@torch.inference_mode()
def evaluate(number, examples):
    model=trace_detail.load_model(number)
    folder=OUT/str(number);folder.mkdir(parents=True,exist_ok=True)
    iou=trace_detail.import_module('000118').iou
    results=[]
    for index,(group,name,field,rgb) in enumerate(examples):
        target=field[None].cuda()
        if rgb is None:rgb=pipeline.render_field(target,*pipeline.ISO,side=64)[0].cpu()
        rgb=rgb[None].cuda()
        bg=rgb.new_tensor(pipeline.BACKGROUND)
        pixels=pipeline.quantize(rgb)
        source=torch.where((pixels==pipeline.quantize(bg)).all(-1,keepdim=True),bg,pixels.float()/255)
        field_code=model.encode(target)
        image_code=model.image_code(source)
        outputs={'Field':model.decode(field_code),'Image':model.decode_image(image_code,source)}
        alpha=target[...,3]
        result=dict(group=group,name=name,latent_mse=float((field_code-image_code).square().mean()))
        for route,value in outputs.items():
            result[route]=dict(voxel_iou=float(iou(value[...,3]>=.5,alpha>=.5)[0]),
                              rgb_mae=float(((value[...,:3]-target[...,:3]).abs().mean(-1)*alpha).sum()/alpha.sum()))
        results.append(result)
        if index in (0,7,16,24):
            if number==143:
                save_image(source[0],folder/f'input-{index}.webp')
                save_image(pipeline.render_field(target,*pipeline.ISO,side=128)[0],folder/f'Target-{index}.webp')
            for route,value in outputs.items():
                save_image(pipeline.render_field(value,*pipeline.ISO,side=128)[0],folder/f'{route}-{index}.webp')
    (folder/'scores.json').write_text(json.dumps(results,indent=2))
    print('Seen evaluation',number,flush=True)
    del model
    torch.cuda.empty_cache()


def report():
    results={int(p.parent.name):json.loads(p.read_text()) for p in OUT.glob('*/scores.json')}
    rows=[]
    for number,entries in sorted(results.items()):
        unseen=json.loads((DATA/str(number)/'voxel-scores.json').read_text())
        for group in ('Singles','Pairs','Four objects'):
            seen=[e for e in entries if e['group']==group];held=list(unseen[group].values())
            values=[mean(e[r]['voxel_iou'] for e in subset) for r in ('Field','Image') for subset in (seen,held)]
            values += [mean(e[r]['rgb_mae'] for e in seen) for r in ('Field','Image')]
            rows.append(f'<tr><th>{number}</th><td>{group}</td>'+''.join(f'<td>{v:.1%}</td>' for v in values)+'</tr>')
    galleries=[]
    if 143 in results:
        for i in (0,7,16,24):
            entry=results[143][i]
            galleries.append(f'<h3>{escape(entry["name"])}</h3><table><tr><th>Input</th><th>Target</th></tr><tr>')
            def img(number,filename):
                encoded=base64.b64encode((OUT/str(number)/filename).read_bytes()).decode('ascii')
                return f'<td><img src="data:image/webp;base64,{encoded}" loading="lazy"></td>'
            galleries.extend(img(143,f'{route}-{i}.webp') for route in ('input','Target'))
            galleries.append('</tr></table><table><tr><th>Experiment</th><th>Image → voxel</th><th>Voxel → voxel</th></tr>')
            for number in sorted(results):
                galleries.append(f'<tr><th>{number}</th>'+''.join(img(number,f'{route}-{i}.webp') for route in ('Image','Field'))+'</tr>')
            galleries.append('</table>')
    page=f'''<!doctype html><meta charset="utf-8"><title>Daytime seen comparison</title>
<style>body{{background:#f1f1f1}}main{{max-width:1024px;margin:auto}}table{{border-collapse:collapse;width:100%;table-layout:fixed}}td,th{{padding:.35rem;text-align:left;border-bottom:1px solid #ccc}}img{{width:100%;display:block}}</style>
<main><h1>Daytime seen versus unseen objects</h1><p><a href="../index.html">Daytime results</a> · <a href="../../../daytime_seen.py">Evaluation script</a></p>
<p>Identical 16 single training entries, 8 actual two-object and 8 four-object compositions. Unseen scores use the existing held-out scenes. RGB error is target-opacity-weighted voxel RGB error; older retained browser weights are mixed precision.</p>
<table><tr><th>Model</th><th>Group</th><th>Seen voxel IoU</th><th>Unseen voxel IoU</th><th>Seen image IoU</th><th>Unseen image IoU</th><th>Seen voxel RGB error</th><th>Seen image RGB error</th></tr>{''.join(rows)}</table>{''.join(galleries)}</main>'''
    (OUT/'index.html').write_text(page)


def main(numbers):
    OUT.mkdir(exist_ok=True)
    examples=list(seen_comparison.examples())
    for n in numbers:
        if (OUT/str(n)/'scores.json').exists():continue
        evaluate(n,examples)
        report()
    report()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('numbers',type=int,nargs='+')
    main(parser.parse_args().numbers)
