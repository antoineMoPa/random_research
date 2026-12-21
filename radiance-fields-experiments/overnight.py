"""Autonomous bounded 125-family experiments, without any remote publication."""
import argparse
import base64
import fcntl
from html import escape
import json
import os
from pathlib import Path
import re
import shutil
import signal
from statistics import mean
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / 'data'
OUT = DATA / 'overnight'
RUNS = OUT / 'runs'
PUBLISHED = HERE / 'model-viewer/published'
BASE = dict(volume=False, grid16=False, chroma=False, image_render=False, dim=4096, rate=.0011)
TRIALS = [
    (137, 'accepted', dict(chroma=True), 'Color and spatial RGB-gradient supervision from 128'),
    (138, 'accepted', dict(volume=True), 'Learned native 3D decoder in place of the tri-plane decoder'),
    (139, 'accepted', dict(grid16=True), 'Retain voxel encoder features at 16³'),
    (140, 'accepted', dict(volume=True, chroma=True), 'Combine 138 native 3D decoder with 137 color supervision'),
    (141, 'best', dict(image_render=True), 'Direct image-space geometry and color supervision'),
    (142, 'best', dict(rate=.002554099295841728), 'Moderately higher learning rate from sweep 132'),
    (143, 'best', dict(dim=2048), 'Halve latent width to test training efficiency'),
    (144, 'best', dict(grid16=True), 'Retain 16³ voxel features on the best decoder configuration'),
    (145, 'best', dict(field_steps=23278, image_steps=15000), 'Half training budget to measure quality versus runtime'),
]



def read(path):
    return json.loads(path.read_text())


def write(path, value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, indent=2))
    pending.replace(path)


def current_viewer():
    return read(PUBLISHED/'recommended.json')['experiment']


def metrics(number):
    p = DATA/str(number)/'voxel-scores.json'
    if not p.exists():
        return None
    values = [row for group in read(p).values() for row in group.values()]
    result = {f'{route.lower()}_{metric}': mean(row[route][metric] for row in values)
              for route in ('Field','Image') for metric in ('voxel_iou','silhouette_iou')}
    import numpy as np
    from PIL import Image
    folder=p.parent
    for route in ('Field','Image'):
        chroma, error = [], []
        for index in range(len(values)):
            for angle in (0,1):
                def load(stem):
                    path=next((folder/(stem+suffix) for suffix in ('.webp','.png')
                               if (folder/(stem+suffix)).is_file()),None)
                    return np.asarray(Image.open(path).convert('RGB'),dtype=np.float32) if path else None
                target, prediction=load(f'Target-{index}-{angle}'),load(f'{route}-{index}-{angle}')
                if target is None or prediction is None:
                    continue
                tc,pc=np.ptp(target,axis=-1),np.ptp(prediction,axis=-1)
                bg=np.array([17,19,26])
                mask=(tc>30)&(np.abs(target-bg).max(-1)>25)&(np.abs(prediction-bg).max(-1)>25)
                if mask.any():
                    chroma.append(float(pc[mask].mean()/tc[mask].mean()))
                    error.append(float(np.abs(prediction[mask]-target[mask]).mean()/255))
        if chroma:
            result[f'{route.lower()}_chroma']=mean(chroma)
            result[f'{route.lower()}_rgb_error']=mean(error)
    return result


def run(command, log, deadline, max_seconds=None):
    # Preserve enough time to kill the whole descendant group before the hard deadline.
    remaining = deadline-time.time()-12
    if remaining <= 0:
        return 'deadline'
    timeout = min(remaining, max_seconds) if max_seconds is not None else remaining
    stop_reason = 'deadline' if timeout == remaining else 'timeout'
    with log.open('a') as stream:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
            return stop_reason


def archive_images(folder):
    # Preserve scores, datasets and reports, including archived HTML text.
    images = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in ('.png','.webp','.jpg','.jpeg')]
    for child in ('architecture','detail-trace'):
        directory = folder/child
        if directory.is_dir():
            images += [p for p in directory.rglob('*') if p.is_file() and p.suffix.lower() in ('.png','.webp','.jpg','.jpeg')]
    if not images and not any('data:image/' in p.read_text(errors='ignore') for p in folder.glob('*.html')):
        return 0
    released = 0
    for path in images:
        released += path.stat().st_size
        path.unlink()
    for path in folder.glob('*.html'):
        text = path.read_text()
        if '<img' not in text:
            continue
        cleaned = re.sub(r'<img\b[^>]*>', '', text, flags=re.I)
        # Architecture/report scripts can still refer to removed images. Keep their text and scores.
        cleaned = cleaned.replace('<main>', '<main><p>Archived report. Images were removed under the retention policy.</p>',1)
        path.write_text(cleaned)
        released += max(0,len(text)-len(cleaned))
    return released


def prune(number, accepted, retain=()):
    protected = {accepted, *retain}
    released = 0
    # Retain accepted weights for comparison/continuations, plus the last two full experiments.
    for folder in DATA.iterdir():
        if not folder.is_dir() or not folder.name.isdecimal():
            continue
        old = int(folder.name)
        if old < number-1 and old not in protected:
            # Dataset and published viewer weights have independent retention.
            for path in folder.glob('runs/**/training.pt'):
                if not (folder/'provenance.json').exists():
                    continue
                released += path.stat().st_size
                path.unlink()
            for path in folder.glob('runs/**/intermediates.pt'):
                released += path.stat().st_size
                path.unlink()
        if old <= number-4 and old not in protected and (folder/'index.html').exists():
            released += archive_images(folder)
    print(f'Pruned {released/2**30:.2f} GiB; free {shutil.disk_usage(ROOT).free/2**30:.2f} GiB',flush=True)
    return released


def prepare(number, parent, config, description):
    path = HERE/f'{number:06}.py'
    recipe = f'''"""Overnight experiment {number}: {description}."""
from functools import partial
from overnight_models import build_model as build, train
CONFIG = {config!r}
build_model = partial(build, volume=CONFIG['volume'], grid16=CONFIG['grid16'])

if __name__ == '__main__':
    train({number}, parent={parent}, description={description!r}, **CONFIG)
'''
    path.write_text(recipe)
    folder = DATA/str(number)
    folder.mkdir(exist_ok=True)
    (folder/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><h1>{number} · {escape(description)}</h1><p>Training in the overnight investigation.</p><a href="../overnight/index.html">Live overnight results</a>')
    for path,prefix,script in [(DATA/'index.html','','../'),(ROOT/'experiments/index.html','../radiance-fields-experiments/data/','../radiance-fields-experiments/')]:
        text=path.read_text()
        if f'Experiment {number} ·' not in text:
            anchor=next(line for line in text.splitlines() if 'Overnight research' in line)
            entry=f'  <li><a href="{prefix}{number}/index.html">Experiment {number} · {escape(description)}</a> · <a href="{script}{number:06}.py">Python script</a></li>'
            path.write_text(text.replace(anchor,anchor+'\n'+entry))
    return folder


def gate_section(number, parent):
    folder = DATA/str(number)
    gate = folder/'quality-gate.json'
    if not gate.exists():
        return
    value = read(gate)
    prior_path=DATA/str(parent)/'quality-gate.json'
    prior=read(prior_path)['prompts'] if prior_path.exists() else {}
    rows=[]
    for name,row in value['prompts'].items():
        baseline=prior.get(name,{}).get('mean_rmse')
        delta=f'{row["mean_rmse"]-baseline:+.5f}' if baseline is not None else '—'
        rows.append(f'<tr><th>{name}</th><td>{row["mean_rmse"]:.5f}</td><td>{row["mean_limit"]:.5f}</td><td>{delta}</td><td>{"Pass" if row["passed"] else "Fail"}</td></tr>')
    section=f'<h2>Physical prompt quality gate</h2><p>Frozen 117 text-to-image teacher, 8,234 training subjects, four prompt groups. Limit from PROCESS.md. <a href="quality-gate.json">Per-object scores</a>.</p><table><tr><th>Group</th><th>RMSE</th><th>Limit</th><th>Change vs {parent}</th><th>Result</th></tr>{"".join(rows)}</table>'
    page=folder/'index.html'
    text=page.read_text()
    if 'Physical prompt quality gate' not in text:
        page.write_text(text.replace('<h2>Unseen geometry</h2>',section+'<h2>Unseen geometry</h2>',1))


# Representative shapes/colored objects, including composed scenes. A small
# summary survives the intentionally archived individual report imagery.
VISUAL_IDS = (0, 6, 7, 14, 22)


def snapshot(number):
    from PIL import Image
    folder = DATA/str(number)
    output = OUT/'visuals'/str(number)
    output.mkdir(parents=True,exist_ok=True)
    samples = read(folder/'examples.json')
    reference = read(DATA/'125/examples.json')
    for index in VISUAL_IDS:
        assert samples[index]['name']==reference[index]['name']
        assert samples[index]['group']==reference[index]['group']
        stems = [f'Image-{index}-{view}' for view in (0,1)] + [f'Field-{index}-{view}' for view in (0,1)]
        if number == 125:
            stems += [f'input-{index}', f'Target-{index}-0', f'Target-{index}-1']
        for stem in stems:
            destination = output/(stem+'.webp')
            if destination.exists():
                continue
            source = next((folder/(stem+suffix) for suffix in ('.webp','.png')
                           if (folder/(stem+suffix)).is_file()),None)
            if source is None:
                continue
            if source.suffix == '.webp':
                shutil.copyfile(source,destination)
            else:
                with Image.open(source) as image:
                    image.save(destination,lossless=True,exact=True)


def visual_report(state):
    reference = read(DATA/'125/examples.json')
    numbers = [125]+[row['number'] for row in state['trials'] if row.get('metrics')]
    html = ['<h2>Matched reconstruction examples</h2>',
            '<p>Five representative unseen scenes. Curated WebP comparisons remain available as older individual report imagery is pruned.</p>']
    def image(number,stem):
        path=OUT/'visuals'/str(number)/(stem+'.webp')
        if not path.exists():
            return '<td>Unavailable</td>'
        encoded=base64.b64encode(path.read_bytes()).decode('ascii')
        return f'<td><img loading="lazy" src="data:image/webp;base64,{encoded}" alt="{number} {stem}"></td>'
    for index in VISUAL_IDS:
        html.append(f'<h3>{escape(reference[index]["name"])}</h3><table class="examples"><tr><th>RGB input</th><th>Voxel target isometric</th><th>Voxel target novel</th></tr><tr>')
        html.extend(image(125,stem) for stem in (f'input-{index}',f'Target-{index}-0',f'Target-{index}-1'))
        html.append('</tr></table><table class="examples"><tr><th>Experiment</th><th>Image → voxel ISO</th><th>Image → voxel novel</th><th>Voxel → voxel ISO</th><th>Voxel → voxel novel</th></tr>')
        for number in numbers:
            html.append(f'<tr><th>{number}</th>')
            html.extend(image(number,f'{route}-{index}-{view}') for route in ('Image','Field') for view in (0,1))
            html.append('</tr>')
        html.append('</table>')
    return ''.join(html)


def report(state):
    rows=[]
    baseline=metrics(125)
    if baseline:
        values=''.join(f'<td>{baseline[k]:.2%}</td>' if k in baseline else '<td>—</td>' for k in ('field_voxel_iou','image_voxel_iou','field_chroma','image_chroma','field_rgb_error','image_rgb_error'))
        rows.append(f'<tr><th><a href="../125/index.html">125</a></th><td>Accepted reference</td><td>—</td><td>Baseline</td><td>56.0</td>{values}<td>Fail</td></tr>')
    for row in state['trials']:
        n=row['number']; score=row.get('metrics') or {}
        vals=''.join(f'<td>{score[k]:.2%}</td>' if k in score else '<td>—</td>' for k in ('field_voxel_iou','image_voxel_iou','field_chroma','image_chroma','field_rgb_error','image_rgb_error'))
        gate=row.get('gate')
        gate_text='Pass' if gate is True else 'Fail' if gate is False else 'Pending'
        rows.append(f'<tr><th><a href="../{n}/index.html">{n}</a></th><td>{escape(row["description"])}</td><td>{row.get("parent","—")}</td><td>{escape(row["status"])}</td><td>{row.get("training_minutes",0):.1f}</td>{vals}<td>{gate_text}</td></tr>')
    best=sorted([r for r in state['trials'] if r.get('metrics')],key=lambda r:r['metrics']['field_voxel_iou'],reverse=True)
    best_text=f'Best overnight field result: {best[0]["number"]} ({best[0]["metrics"]["field_voxel_iou"]:.2%}).' if best else 'No overnight results yet.'
    trace_link = '<p><a href="detail-trace.html">Spatial color and opacity bit-density trace</a></p>' if (OUT/'detail-trace.html').is_file() else ''
    page=f'''<!doctype html><meta charset="utf-8"><title>Overnight radiance research</title>
<style>body{{background:#f1f1f1}}main{{max-width:1024px;margin:auto}}table{{border-collapse:collapse}}td,th{{padding:.45rem;text-align:left;border-bottom:1px solid #ccc}}.scroll{{overflow:auto}}.examples{{width:100%;table-layout:fixed}}.examples img{{width:100%;display:block}}</style>
<main><h1>Overnight radiance research</h1><p><a href="../index.html">Experiments</a> · <a href="../../overnight.py">Controller</a> · <a href="state.json">Structured results</a></p>
<p>Deadline {time.strftime('%Y-%m-%d %H:%M:%S %Z',time.localtime(state['deadline']))}. Status: {escape(state['status'])}. Local viewer: {state['accepted']}. No GitHub pushes.</p>
<p>{best_text} Geometry is the primary selection metric. All candidates use the same training corpus. 137–144 use the full voxel/image schedule; 145 tests half the steps. Exploratory combinations use their measured geometry and color results to choose the next recipe. Promotion requires the four physical prompt groups to pass the frozen RMSE gate and a geometry improvement.</p>
<p>Disk free: {shutil.disk_usage(ROOT).free/2**30:.1f} GiB. Old checkpoint and report imagery retention follows PROCESS.md, with the accepted model retained for comparisons.</p>
<div class="scroll"><table><tr><th>Experiment</th><th>Change</th><th>Parent</th><th>Status</th><th>Minutes</th><th>Voxel IoU</th><th>Image IoU</th><th>Voxel chroma</th><th>Image chroma</th><th>Voxel RGB error</th><th>Image RGB error</th><th>Prompt gate</th></tr>{''.join(rows)}</table></div>{trace_link}{visual_report(state)}</main>'''
    write(OUT/'state.json',state)
    pending=OUT/'index.pending';pending.write_text(page);pending.replace(OUT/'index.html')


def promote(number):
    # Export only a verified passing model. All variants use the local funnel codec.
    return [sys.executable,'-u',str(HERE/'overnight_promote.py'),str(number)]


def select_configuration(state, mode):
    accepted = state['accepted']
    config = dict(BASE)
    if accepted != 125:
        config.update(read(DATA/str(accepted)/'provenance.json')['architecture'])
    if mode == 'accepted':
        return config, accepted
    # Preserve field quality first. Within 1.5 points of the strongest field model,
    # choose the combination with the best image reconstruction and RGB detail.
    candidates = [r for r in state['trials'] if r.get('metrics')]
    if not candidates:
        return config, accepted
    best_field = max(r['metrics']['field_voxel_iou'] for r in candidates)
    viable = [r for r in candidates if r['metrics']['field_voxel_iou'] >= best_field-.015]
    def score(row):
        m = row['metrics']
        return (m['field_voxel_iou'] + .5*m['image_voxel_iou'] +
                .05*min(1, m.get('field_chroma', 0)) + .025*min(1, m.get('image_chroma', 0)))
    winner = max(viable,key=score)
    return dict(winner['configuration']), winner['number']


def finish_trial(state, row, deadline):
    number, accepted = row['number'], row['parent']
    folder = DATA/str(number)
    record = read(folder/'provenance.json')
    row['parameters'] = record['parameters']
    row['training_minutes'] = (record['field_training_seconds'] + record['image_training_seconds'])/60
    row['metrics'] = metrics(number)
    snapshot(number)
    row['status'] = 'Scoring prompt gate'
    report(state)
    if (folder/'quality-gate.json').exists():
        result = 0
    else:
        result = run([sys.executable,'-u',str(HERE/'overnight_gate.py'),str(number)],
                     RUNS/f'gate-{number}.log',deadline,max_seconds=35*60)
    if result == 0:
        gate=read(folder/'quality-gate.json')
        row['gate']=gate['passed']
        row['prompt_rmse']={k:v['mean_rmse'] for k,v in gate['prompts'].items()}
        gate_section(number,accepted)
        original=metrics(accepted); candidate=row['metrics']
        improve=(candidate['field_voxel_iou']>=original['field_voxel_iou']+.003 or
                 (candidate['field_voxel_iou']>=original['field_voxel_iou']-.005 and
                  candidate['image_voxel_iou']>=original['image_voxel_iou']+.005))
        if gate['passed'] and improve:
            result=run(promote(number),RUNS/f'promote-{number}.log',deadline)
            if result==0:
                state['accepted']=number
                row['status']='Accepted and promoted locally'
            else:
                row['status']='Gate passed; local export failed'
        else:
            row['status']='Completed; gate or geometry criterion not met'
    else:
        row['status']='Deadline stopped prompt gate' if result=='deadline' else f'Completed training; gate failed to execute ({result})'
        record=read(folder/'provenance.json');record['quality_accepted']=False
        record['quality_criterion']='Incomplete physical prompt gate'
        write(folder/'provenance.json',record)
    if time.time()+30<deadline:
        row['pruned_bytes']=prune(number,state['accepted'])
    report(state)
    return result


def main(deadline, resume=False):
    OUT.mkdir(exist_ok=True); RUNS.mkdir(exist_ok=True)
    with (RUNS/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if resume:
            state=read(OUT/'state.json')
            assert state['deadline']==deadline
            assert state['accepted']==current_viewer()
            state['status']='Running'
            for row in state['trials']:
                if 'training_minutes' not in row and (DATA/str(row['number'])/'provenance.json').exists():
                    record=read(DATA/str(row['number'])/'provenance.json')
                    row['parameters']=record['parameters']
                    row['training_minutes']=(record['field_training_seconds']+record['image_training_seconds'])/60
            for row in state['trials']:
                if row['status'] in ('Training','Scoring prompt gate'):
                    folder=DATA/str(row['number'])
                    if (folder/'provenance.json').exists() and 'Unseen geometry' in (folder/'index.html').read_text():
                        print('Resuming after completed training',row['number'],flush=True)
                        if finish_trial(state,row,deadline)=='deadline':
                            state['status']='Stopped at time limit'
                            report(state)
                            return
                    else:
                        raise RuntimeError(f'Missing completed result for handoff trial {row["number"]}')
            report(state)
        else:
            accepted=current_viewer()
            state=dict(deadline=deadline,accepted=accepted,status='Running',trials=[])
            prune(136,accepted)
            report(state)
            if not (DATA/str(accepted)/'quality-gate.json').exists():
                result=run([sys.executable,'-u',str(HERE/'overnight_gate.py'),str(accepted)],RUNS/f'gate-{accepted}.log',deadline,max_seconds=35*60)
                print('Baseline gate:',result,flush=True)
        for number,mode,changes,description in TRIALS:
            if any(r['number']==number for r in state['trials']):
                continue
            accepted=state['accepted']
            config, source=select_configuration(state,mode)
            if all(config.get(key)==value for key,value in changes.items()):
                continue
            config.update(changes)
            if any(r['configuration']==config and r.get('metrics') for r in state['trials']):
                continue
            if mode=='best':
                description += f' on the strongest comparable recipe ({source})'
            # Estimate full training time from completed trials. Reserve time for prompt scoring.
            durations=[r['training_minutes'] for r in state['trials'] if r.get('training_minutes')]
            estimate=mean(durations) if durations else 65
            estimate*=max(.7, (config['dim']/4096)**.6)
            # Leave full training and gate time when practical, and never start with less than 25 min.
            # Reserve 12 minutes for the final spatial detail diagnostic.
            trial_deadline = deadline
            if number==145:
                estimate = max(30, estimate*.5+8)
                trial_deadline = deadline-12*60
            if time.time()+max(25,estimate*.85+7)*60>=trial_deadline:
                state['status']='Stopped before deadline; insufficient time for another training and gate'
                break
            folder=prepare(number,accepted,config,description)
            row=dict(number=number,parent=accepted,recipe_source=source,description=description,status='Training',configuration=config)
            state['trials'].append(row);report(state)
            print(number,description,config,flush=True)
            result=run([sys.executable,'-u',str(HERE/f'{number:06}.py')],RUNS/f'train-{number}.log',trial_deadline,max_seconds=160*60)
            if result!=0:
                row['status']='Deadline stopped training' if result=='deadline' else f'Training failed ({result})'
                report(state)
                if result=='deadline':break
                continue
            if finish_trial(state,row,trial_deadline)=='deadline':
                break
        if state['status']=='Running':
            state['status']='Stopped at time limit' if time.time()+25*60>=deadline else 'All planned trials completed'
        if time.time()+5*60<deadline:
            final_status=state['status']
            state['status']='Running final spatial detail diagnostic'
            report(state)
            candidates=[r['number'] for r in state['trials'] if r.get('metrics')]
            numbers=list(dict.fromkeys([125,141,143]+([144] if 144 in candidates else [])+([145] if 145 in candidates else [])))
            numbers=[n for n in numbers if n==125 or n in candidates]
            command=[sys.executable,'-u',str(HERE/'overnight_detail.py'),*map(str,numbers)]
            result=run(command,RUNS/'final-detail.log',deadline,max_seconds=12*60)
            state['diagnostics']='Completed' if result==0 else f'Incomplete ({result})'
            state['status']=final_status
        report(state)
        print(state['status'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('deadline',type=float)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    main(args.deadline,args.resume)
