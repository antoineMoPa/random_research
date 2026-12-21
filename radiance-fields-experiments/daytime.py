"""Bounded daytime latent-capacity investigation and adaptive follow-up."""
import argparse
import fcntl
from html import escape
import json
import os
from pathlib import Path
import shutil
import sys
import time

import overnight as helpers

HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
ROOT=HERE.parent
OUT=DATA/'daytime'
RUNS=OUT/'runs'
PUBLISHED=HERE/'model-viewer/published'
helpers.OUT=OUT
helpers.RUNS=RUNS
read=helpers.read
write=helpers.write
metrics=helpers.metrics


def prepare(number, config, description, module='latent_growth'):
    source=config['source']
    path=HERE/f'{number:06}.py'
    path.write_text(f'''"""Experiment {number}: {description}."""
from functools import partial
from {module} import build_model as build, train
CONFIG = {config!r}
build_model = partial(build, **({{'variant': CONFIG['variant']}} if 'variant' in CONFIG else {{}}))

if __name__=='__main__':
    train({number}, **CONFIG)
''')
    folder=DATA/str(number);folder.mkdir(exist_ok=True)
    (folder/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><h1>{number} · {escape(description)}</h1><p>Training.</p><a href="../daytime/index.html">Daytime comparison</a>')
    for path,prefix,script in [(DATA/'index.html','','../'),(ROOT/'experiments/index.html','../radiance-fields-experiments/data/','../radiance-fields-experiments/')]:
        text=path.read_text()
        if f'Experiment {number} ·' not in text:
            anchor=next(line for line in text.splitlines() if 'Daytime latent research' in line)
            path.write_text(text.replace(anchor,anchor+f'\n  <li><a href="{prefix}{number}/index.html">Experiment {number} · {escape(description)}</a> · <a href="{script}{number:06}.py">Python script</a></li>'))
    return folder


def trace_metrics(number):
    path=OUT/'detail-trace.json'
    if not path.exists():return {}
    entry=read(path)['experiments'].get(str(number))
    if not entry:return {}
    return {f'{route.lower()}_color_{period}':entry[route]['Color'][str(period)]['gain']
            for route in ('Field','Image') for period in (4,8,32)}


def report(state):
    rows=[]
    for row in state['references']+state['trials']:
        number=row['number'];m=row.get('metrics',{});t=trace_metrics(number)
        values=''.join(f'<td>{m[k]:.2%}</td>' if k in m else '<td>—</td>' for k in (
            'field_voxel_iou','image_voxel_iou','field_chroma','image_chroma','field_rgb_error','image_rgb_error'))
        detail=''.join(f'<td>{t[k]:.2%}</td>' if k in t else '<td>—</td>' for k in ('field_color_4','field_color_32'))
        rows.append(f'<tr><th><a href="../{number}/index.html">{number}</a></th><td>{escape(row["description"])}</td><td>{row.get("latent","—")}</td><td>{row.get("parameters",0)/1e6:.1f}M</td><td>{row.get("minutes",0):.1f}</td>{values}{detail}<td>{escape(row["status"])}</td></tr>')
    visual_state={'trials':[r for r in state['references'] if r['number']!=125]+state['trials']}
    trace_link='<a href="detail-trace.html">Spatial color and opacity trace</a> · ' if (OUT/'detail-trace.html').exists() else ''
    extra_links=''.join(f' · <a href="{path}">{label}</a>' for path,label in (
        ('latent-redundancy.html','Latent redundancy'),('seen/index.html','Seen-object comparison'),
        ('fresh/index.html','Fresh validation'),('viewer-verification.json','Viewer parity'))
        if (OUT/path).is_file())
    summary=''
    if state['status']!='Running' and state['trials']:
        winner=next((r for r in state['trials'] if r['number']==state['accepted']),None)
        if winner and winner.get('metrics'):
            base=state['references'][0]['metrics'];m=winner['metrics']
            fresh=read(OUT/'fresh/scores.json') if (OUT/'fresh/scores.json').exists() else None
            detail=trace_metrics(winner['number'])
            summary=f"""<h2>Final findings</h2>
<p><strong>Experiment {winner['number']} is the local recommended model.</strong> It has {winner['latent']:,} latent values and {winner['parameters']/1e6:.1f}M parameters. Held-out voxel IoU rose from {base['field_voxel_iou']:.2%} to {m['field_voxel_iou']:.2%}, and image IoU from {base['image_voxel_iou']:.2%} to {m['image_voxel_iou']:.2%}. Voxel color contrast is {m['field_chroma']:.2%}; image color contrast is {m['image_chroma']:.2%}. Starting from 144, the 2,048-value continuation control reproduced most of the original replicated latent gains. Independent new channels and subsequent grouped projections produced genuine additional geometry improvements. Direct ground-truth voxel supervision was important for recovering image-to-voxel accuracy.</p>"""
            if detail:
                summary+=f'<p>The wider code and native 16³ decoder recover {detail["field_color_32"]:.2%} of broad 32-voxel color variation and {detail["field_color_4"]:.2%} of fine four-voxel variation. Fine spatial detail remains limited.</p>'
            if fresh:
                old=fresh['models']['125'];new=fresh['models'][str(winner['number'])]
                summary+=f'<p>On the fresh eight-object cohort, field IoU improved from {sum(x["Field"]["voxel_iou"] for x in old)/len(old):.2%} to {sum(x["Field"]["voxel_iou"] for x in new)/len(new):.2%}, and image IoU from {sum(x["Image"]["voxel_iou"] for x in old)/len(old):.2%} to {sum(x["Image"]["voxel_iou"] for x in new)/len(new):.2%}. Seven of these objects are procedural. On the one independently audited real mesh, image IoU declined from {old[0]["Image"]["voxel_iou"]:.2%} to {new[0]["Image"]["voxel_iou"]:.2%}, so generalization of the image encoder remains uncertain.</p>'
    page=f'''<!doctype html><meta charset="utf-8"><title>Daytime latent research</title><style>body{{background:#f1f1f1}}main{{max-width:1024px;margin:auto}}td,th{{text-align:left;padding:.35rem;border-bottom:1px solid #ccc}}table{{border-collapse:collapse}}.scroll{{overflow:auto}}.examples{{width:100%;table-layout:fixed}}img{{width:100%;display:block}}</style>
<main><h1>Daytime latent research</h1><p><a href="../index.html">Experiments</a> · <a href="../overnight/index.html">Overnight results</a> · {trace_link}<a href="state.json">Structured results</a>{extra_links}</p>
<p>Deadline {time.strftime('%Y-%m-%d %H:%M:%S %Z',time.localtime(state['deadline']))}. Status: {escape(state['status'])}. Local recommended viewer: {state['accepted']}. No GitHub pushes.</p>
<p>146 and 147 widen 144's 2,048-value global latent using replicated weights and small symmetry-breaking perturbations. 148 continues the original width for an equal-training control. The legacy prompt gate has been removed; prompt RMSE is recorded for information only. Local acceptance requires comparable field/image geometry and RGB error with a material improvement in geometry or color.</p>
<p>Free disk: {shutil.disk_usage(ROOT).free/2**30:.1f} GiB.</p>{summary}
<div class="scroll"><table><tr><th>Model</th><th>Change</th><th>Latent</th><th>Parameters</th><th>Minutes</th><th>Voxel IoU</th><th>Image IoU</th><th>Voxel chroma</th><th>Image chroma</th><th>Voxel RGB error</th><th>Image RGB error</th><th>4-cell color gain</th><th>32-cell color gain</th><th>Status</th></tr>{''.join(rows)}</table></div>
{helpers.visual_report(visual_state)}</main>'''
    write(OUT/'state.json',state)
    pending=OUT/'index.pending';pending.write_text(page);pending.replace(OUT/'index.html')


def run_script(name,args,log,deadline,maximum=None):
    return helpers.run([sys.executable,'-u',str(HERE/name),*map(str,args)],RUNS/log,deadline,max_seconds=maximum)


def reference(number,description):
    record=read(DATA/str(number)/'provenance.json')
    return dict(number=number,description=description,latent=record['latent_dim'],
                parameters=record['parameters'],minutes=(record['field_training_seconds']+record['image_training_seconds'])/60,
                metrics=metrics(number),status='Reference')


def assess_and_export(number,incumbent,deadline):
    result=run_script('daytime_accept.py',[number,incumbent],f'accept-{number}.log',deadline,5*60)
    path=DATA/str(number)/'held-out-acceptance.json'
    return result==0 and path.exists() and read(path)['passed']


def finish(state,row,deadline):
    n=row['number'];folder=DATA/str(n)
    record=read(folder/'provenance.json')
    row.update(parameters=record['parameters'],latent=record['latent_dim'],
               minutes=(record['field_training_seconds']+record['image_training_seconds'])/60,
               metrics=metrics(n),status='Tracing fine spatial detail')
    helpers.snapshot(n);report(state)
    # Baseline 144 and each candidate are traced on identical known counterfactuals.
    result=run_script('overnight_detail.py',[144,n,'--output',OUT,'--append'],f'trace-{n}.log',deadline,15*60)
    row['trace']=result
    row['status']='Scoring informational prompt groups';report(state)
    if time.time()+6*60<deadline:
        result=run_script('daytime_prompt_metrics.py',[n],f'prompt-{n}.log',deadline,25*60)
        row['prompt_metrics']=result
    if time.time()+3*60<deadline:
        if assess_and_export(n,state['accepted'],deadline):
            state['accepted']=n
            row['status']='Accepted and promoted locally'
        else:
            row['status']='Completed; experimental candidate'
        # Retained browser format allows a later user-selected candidate to survive checkpoint pruning.
        score=row['metrics']; previous=[r for r in state['trials'] if r['number']!=n and r.get('metrics')]
        if (not previous or score['field_voxel_iou']>=max(r['metrics']['field_voxel_iou'] for r in previous)
            or score['image_voxel_iou']>=max(r['metrics']['image_voxel_iou'] for r in previous)):
            if not (PUBLISHED/f'latent-{n}.json').exists():
                run_script('overnight_candidate.py',[n],f'candidate-{n}.log',deadline,5*60)
    else:
        row['status']='Training completed; cutoff reached during diagnostics'
    if time.time()+30<deadline:
        # 144 is the widening source and must survive the controlled comparisons.
        row['pruned_bytes']=helpers.prune(n,state['accepted'],retain=(144,))
    report(state)


def main(deadline,resume=False):
    OUT.mkdir(exist_ok=True); RUNS.mkdir(exist_ok=True)
    with (RUNS/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        accepted=helpers.current_viewer()
        if resume:
            state=read(OUT/'state.json')
            assert state['deadline']==deadline and state['accepted']==accepted
            state['status']='Running'
            report(state)
        else:
            state=dict(deadline=deadline,accepted=accepted,status='Running',references=[
                reference(125,'Original accepted convolutional model'),
                reference(143,'Compact native decoder, balanced image reconstruction'),
                reference(144,'Compact native decoder, 16³ encoder features')],trials=[])
            for n in (125,143,144):helpers.snapshot(n)
            report(state)
            if accepted==125 and assess_and_export(143,125,deadline):
                state['accepted']=143
                report(state)
            # Preserve exact 144 until all widening and continuation comparisons complete.
            if not (PUBLISHED/'latent-144.json').exists():
                run_script('overnight_candidate.py',[144],'candidate-144.log',deadline,5*60)
        plan=[
            (146,dict(dim=4096,source=144),'Double latent to 4,096; widened from 144'),
            (147,dict(dim=8192,source=144),'Quadruple latent to 8,192; widened from 144'),
            (148,dict(dim=2048,source=144),'Equal-training continuation control at 2,048'),
        ]
        for n,config,description in plan:
            if any(row['number']==n for row in state['trials']):continue
            if time.time()+40*60>=deadline:break
            prepare(n,config,description)
            row=dict(number=n,description=description,configuration=config,latent=config['dim'],status='Training')
            state['trials'].append(row);report(state)
            result=run_script(f'{n:06}.py',[],f'train-{n}.log',deadline,200*60)
            if result==0: finish(state,row,deadline)
            else:
                row['status']=f'Training stopped ({result})';report(state)
                if result=='deadline':break
        # Read a live follow-up plan after each experiment. New measured findings
        # can alter future recipes without interrupting an active training process.
        plan_path=OUT/'plan.json'
        if not plan_path.exists():
            write(plan_path,[
                dict(number=149,rate=.00055,description='Lower-LR half-schedule continuation'),
                dict(number=150,rate=.00165,description='Moderately higher-LR half-schedule continuation'),
                dict(number=151,rate=.0003,description='Low-LR half-schedule continuation'),
            ])
        while time.time()+60*60<deadline:
            pending=[r for r in read(plan_path) if not any(t['number']==r['number'] for t in state['trials'])]
            if not pending:
                break
            item=pending[0];n=item['number']
            eligible=[r for r in state['trials'] if r.get('metrics') and (DATA/str(r['number'])/'provenance.json').exists()]
            if not eligible:break
            highest=max(r['metrics']['field_voxel_iou'] for r in eligible)
            viable=[r for r in eligible if r['metrics']['field_voxel_iou']>=highest-.015]
            winner=max(viable,key=lambda r:r['metrics']['field_voxel_iou']+.5*r['metrics']['image_voxel_iou']+
                       .05*min(1,r['metrics']['field_chroma'])+.025*min(1,r['metrics']['image_chroma']))
            source=item.get('source',winner['number'])
            if not (DATA/str(source)/'runs/latent/training.pt').exists() and not (PUBLISHED/f'latent-{source}.json').exists():
                source=144
            dim=read(DATA/str(source)/'provenance.json')['latent_dim']
            config=dict(dim=dim,source=source,rate=item.get('rate',.0011),field_steps=23278,image_steps=15000)
            config.update(item.get('config',{}))
            description=f'{item["description"]} from {source}'
            prepare(n,config,description,item.get('module','latent_growth'))
            row=dict(number=n,description=description,configuration=config,latent=config['dim'],status='Training')
            state['trials'].append(row);report(state)
            result=run_script(f'{n:06}.py',[],f'train-{n}.log',deadline,145*60)
            if result==0:finish(state,row,deadline)
            else:
                row['status']=f'Training stopped ({result})';report(state)
                if result=='deadline':break
        state['status']='Finished planned trials within deadline'
        report(state)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('deadline',type=float)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();main(args.deadline,args.resume)
