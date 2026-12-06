"""Sequential capacity comparisons with explicit returns and wall-clock stop rules."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import nbformat
import torch
from .core import Config, Cycle, DirectField
from .reporting import write_json


IMAGE_METRICS = ('first_image_psnr', 'six_view_psnr', 'last_image_psnr')
NOISE_KEYS = ('text_image_background_difference_rms', 'learned_image_background_difference_rms',
              'physical_novel_foreground_difference_rms')


def parameter_counts(config):
    with torch.device('meta'):
        chain = sum(p.numel() for p in Cycle(config).parameters())
        direct = sum(p.numel() for p in DirectField(config).parameters())
    return dict(chain=chain, direct=direct, total=chain+direct)


def next_config(config):
    before = parameter_counts(config)['total']
    candidates = [Config(**{**asdict(config), 'width': width})
                  for width in range(config.width+4, config.width*2+4, 4)]
    return min(candidates, key=lambda item:abs(parameter_counts(item)['total']/before-1.5))


def diminishing_returns(records):
    """Require two successive weak image gains, with no substantial physical gain."""
    complete = [row for row in records if row.get('status') == 'complete']
    return len(complete) >= 2 and all(
        row['mean_image_gain'] < 0.5 and row['physical_gain'] < 0.2
        for row in complete[-2:])


def create_notebook(root, number, parent, config, reference, source_commit):
    folder = root/'radiance-fields-experiments'
    n = nbformat.read(folder/'000002.ipynb',4)
    n.cells = n.cells[:15]  # Leave the committed template's results in its own version.
    before, after = parameter_counts(reference), parameter_counts(config)
    n.cells[0].source = f'''# Radiance fields · experiment {number} — width {reference.width} → {config.width}

Another roughly 50% capacity increase over [experiment {parent}]({parent:06d}.ipynb), fitted from scratch on the same four objects and training schedule. Chain parameters grow **{before['chain']:,} → {after['chain']:,}**; combined trainable parameters grow **{before['total']:,} → {after['total']:,} (+{100*(after['total']/before['total']-1):.2f}%)**. The frozen MiniLM encoder is unchanged.

GELU, target tensors, resolutions, tokens, heads, blocks, losses, seeds, and optimizer policy remain fixed. All support files are under `data/{number}/`. The activation comparison remains deferred.

This is part of a sequential sweep with a one-hour wall-clock limit. A diminishing-returns stop needs two successive increases with less than **0.5 dB (Higher is better)** mean gain over the three learned image outputs' PSNR (Higher is better), and less than **0.2 dB (Higher is better)** physical foreground PSNR (Higher is better) gain. First/final phase checkpoints limit disk use without changing training updates.'''
    for cell in n.cells[1:]:
        s = cell.source
        s = s.replace('REFERENCE_CONFIG = Config(image_side=64, field_side=32, tokens=8, width=48, heads=4, blocks=2)',
                      f'REFERENCE_CONFIG = Config(image_side=64, field_side=32, tokens=8, width={reference.width}, heads=4, blocks=2)')
        s = s.replace("'width': 72",f"'width': {config.width}")
        s = s.replace("ARTIFACTS = SUPPORT / '2'",f"ARTIFACTS = SUPPORT / '{number}'")
        s = s.replace("RUN = ARTIFACTS / 'runs/width72'",f"RUN = ARTIFACTS / 'runs/width{config.width}'")
        s = s.replace("LOCKED_RUN = SUPPORT / '1/runs/width48'",f"LOCKED_RUN = SUPPORT / '{parent}/runs/width{reference.width}'")
        s = s.replace("locked_record = json.loads((SUPPORT / '1/locked.json').read_text())",
                      f"reference_record = json.loads((SUPPORT / '{parent}/provenance.json').read_text())")
        s = s.replace('locked_record','reference_record')
        s = s.replace('manifest = dict(experiment=2,',f'manifest = dict(experiment={number},')
        s = s.replace("reference_commit=reference_record['source_commit']",f"reference_commit='{source_commit}', reference_experiment={parent}")
        s = s.replace('data/2/','data/'+str(number)+'/')
        s = s.replace('experiment 2','experiment '+str(number)).replace('Experiment 2','Experiment '+str(number))
        s = s.replace('width 72',f'width {config.width}').replace('width72',f'width{config.width}')
        s = s.replace("label='Experiment 1: width 48'",f"label='Experiment {parent}: width {reference.width}'")
        s = s.replace(f"label='Experiment {number}: width {config.width}'",f"label='Experiment {number}: width {config.width}'")
        s = s.replace('width-48 predictions',f'width-{reference.width} predictions')
        s = s.replace('width-72 predictions',f'width-{config.width} predictions')
        s = s.replace('batch=192)', 'batch=192, deadline=TRAINING_DEADLINE)')
        s = s.replace('report_every=250)', 'report_every=1750, deadline=TRAINING_DEADLINE)')
        cell.source = s
        if cell.cell_type=='code':
            cell.outputs=[];cell.execution_count=None
    n.cells[1].source = n.cells[1].source.replace(
        f"LOCKED_RUN = SUPPORT / '{parent}/runs/width{config.width}'",
        f"LOCKED_RUN = SUPPORT / '{parent}/runs/width{reference.width}'")
    n.cells[11].source = f'''## Image → six views

Mesh six-view targets, width-{reference.width} predictions, and width-{config.width} predictions are shown explicitly. Each panel contains the complete 2×3 camera grid: −X, +X, −Y / +Y, −Z, +Z. PSNR (Higher is better) uses dB (Higher is better).'''
    # The predecessor must be a completed, verified version. No hidden retraining of it.
    n.cells[6].source = f'''reference_checkpoint = SUPPORT / '{parent}' / reference_record['checkpoint']
assert hashlib.sha256(reference_checkpoint.read_bytes()).hexdigest() == reference_record['checkpoint_sha256']
reference_saved = torch.load(reference_checkpoint, weights_only=True)
assert reference_saved['config'] == asdict(REFERENCE_CONFIG)
reference_model = Cycle(REFERENCE_CONFIG)
reference_model.load_state_dict(reference_saved['state']); reference_model.eval()
reference_direct = torch.load(LOCKED_RUN / 'direct.pt', weights_only=True)
reference_fields = reference_direct['field']
reference_metrics = evaluate(reference_model,data,reference_fields)
write_json(ARTIFACTS / 'reference-metrics.json',reference_metrics)
write_json(ARTIFACTS / 'reference-source.json',dict(experiment={parent},
    checkpoint=str(reference_checkpoint.relative_to(ROOT)), sha256=reference_record['checkpoint_sha256']))
print('Reference: completed experiment {parent}')
print_metrics(reference_metrics)'''
    n.cells[1].source += '''\nimport os, time
limit = os.environ.get('RADIANCE_TRAINING_DEADLINE')
TRAINING_DEADLINE = float(limit) if limit else None
write_json(RUN / 'kernel.json',dict(pid=os.getpid(),started=time.time()))
'''
    n.cells[5].source = n.cells[5].source.replace("print('Dataset SHA-256:', dataset_hash)",
        "assert dataset_hash == reference_record['dataset_sha256']\nprint('Dataset SHA-256:', dataset_hash)")
    # Remove stale fresh-clone guidance: this sweep explicitly requires its completed predecessor.
    n.cells[4].source = '''## Fixed targets and completed predecessor

Reuse the exact car, bench, streetlamp, and apple dataset from experiment 1 and the completed predecessor's fitted checkpoint. Dataset and checkpoint SHA-256 values must match provenance. This notebook never trains or overwrites its predecessor. All physical views and foreground/background masks stay fixed.'''
    n.metadata['radiance_experiment'] = dict(number=number,locked=False,reference=parent,status='pending')
    for cell in n.cells:
        if cell.cell_type=='code': compile(cell.source,'<generated-experiment>','exec')
    path = folder/f'{number:06d}.ipynb'
    with path.open('x') as handle: nbformat.write(n,handle)
    return path


def finish_notebook(root,number,parent,config,reference,source_commit,elapsed,schedule=None,description=None):
    folder=root/'radiance-fields-experiments';data=folder/'data';out=data/str(number)
    metrics=json.loads((out/'metrics.json').read_text())
    previous=json.loads((out/'reference-metrics.json').read_text())
    noise=json.loads((out/'noise.json').read_text())
    deltas={key:sum(row[key]-previous[name][key] for name,row in metrics.items())/len(metrics)
            for key in (*IMAGE_METRICS,'cycle_foreground_psnr')}
    noise_changes={}
    for key in NOISE_KEYS:
        before=sum(row[key] for row in noise['reference'].values())/len(noise['reference'])
        after=sum(row[key] for row in noise['larger'].values())/len(noise['larger'])
        noise_changes[key]=100*(after/before-1)
    schedule = schedule or dict(coordinate_text_to_field=3000,each_stage_pretrain=1750,full_chain_finetune=1750,extra_full_chain=1750)
    manifest=json.loads((out/f'runs/width{config.width}/run.json').read_text())
    checkpoint=out/f"runs/width{config.width}/post-joined-stages/post_joint-{schedule['extra_full_chain']:05d}/training.pt"
    record=dict(number=number,parent=parent,locked=False,source_commit=source_commit,
        config=asdict(config),schedule=schedule,activation='GELU',
        learning_rates=dict(pretrain=manifest.get('pretrain_lr',0.002),full_chain=manifest.get('joint_lr',0.0002)),
        dataset_sha256=json.loads((out/f'runs/width{config.width}/run.json').read_text())['dataset_sha256'],
        checkpoint=str(checkpoint.relative_to(out)),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        shared_model_sha256=hashlib.sha256((data/'radiance_cycle/core.py').read_bytes()).hexdigest())
    write_json(out/'provenance.json',record)
    row=dict(number=number,parent=parent,width=config.width,parameters=parameter_counts(config),
        status='complete',elapsed_seconds=elapsed,deltas=deltas,noise_changes=noise_changes,
        mean_image_gain=sum(deltas[key] for key in IMAGE_METRICS)/len(IMAGE_METRICS),
        physical_gain=deltas['cycle_foreground_psnr'])
    lines=[f'## Result: experiment {parent} → {number}', '',
        description or 'Matched update budget, targets, seeds, activations, and optimizer policy. Each width is one seeded fit.', '',
        '| Object | First-image PSNR (Higher is better), dB (Higher is better) | Six-view PSNR (Higher is better), dB (Higher is better) | Final-image PSNR (Higher is better), dB (Higher is better) | Physical foreground PSNR (Higher is better), dB (Higher is better) |',
        '|---|---:|---:|---:|---:|']
    for name,values in metrics.items():
        pairs=[f'{previous[name][key]:.2f} → {values[key]:.2f}' for key in (*IMAGE_METRICS,'cycle_foreground_psnr')]
        lines.append('| '+name+' | '+' | '.join(pairs)+' |')
    lines += ['', f"Mean learned-image gain (three outputs), PSNR (Higher is better): **{row['mean_image_gain']:+.2f} dB (Higher is better)**. "
        f"Physical foreground PSNR (Higher is better): **{row['physical_gain']:+.2f} dB (Higher is better)**.", '',
        'Mean high-frequency residual RMS changes (Lower is better): '
        f"text→image background **{noise_changes[NOISE_KEYS[0]]:+.1f}%**, "
        f"learned-image background **{noise_changes[NOISE_KEYS[1]]:+.1f}%**, "
        f"physical foreground **{noise_changes[NOISE_KEYS[2]]:+.1f}%**. "
        'Negative percentages indicate less residual variation. Structured detail/geometry errors also contribute; '
        'this is not pure stochastic noise. No generalization or repeated-seed claim is made.']
    path=folder/f'{number:06d}.ipynb';n=nbformat.read(path,4)
    n.cells.append(nbformat.v4.new_markdown_cell('\n'.join(lines)))
    n.metadata['radiance_experiment']['status']='complete'
    nbformat.validate(n);nbformat.write(n,path)
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    write_json(out/'sweep-result.json',row)
    return row


def write_summary(data,state):
    summary = data/'sweep'
    summary.mkdir(parents=True,exist_ok=True)
    write_json(summary/'summary.json',state)
    lines=['# Sequential capacity sweep', '',
        f"Started: {state['started_utc']}. Hard deadline: {state['hard_deadline_utc']}.",
        f"Status: **{state['status']}**. Stop reason: {state.get('stop_reason','not reached yet')}.", '',
        'Matched 3,000 coordinate-field / 1,750 each-stage / 1,750 full-chain / 1,750 extra full-chain updates. '
        'GELU, four target objects, resolutions, heads, tokens, blocks, losses, and seeds are held fixed. '
        'Stop on two successive mean image gains below 0.5 dB (Higher is better) in PSNR (Higher is better), '
        'with physical gains below 0.2 dB (Higher is better). Also stop before another complete run cannot fit the remaining hour. '
        'The last two minutes are reserved for clean shutdown and reports.', '',
        '| Experiment | Width | Trainable parameters | Mean image gain PSNR (Higher is better), dB (Higher is better) | Physical gain PSNR (Higher is better), dB (Higher is better) | Minutes | Status |',
        '|---|---:|---:|---:|---:|---:|---|']
    for row in state['runs']:
        lines.append(f"| [{row['number']}](../../{row['number']:06d}.ipynb) | {row['width']} | {row['parameters']['total']:,} | "
            f"{row.get('mean_image_gain',float('nan')):+.2f} | {row.get('physical_gain',float('nan')):+.2f} | "
            f"{row.get('elapsed_seconds',0)/60:.1f} | {row['status']} |")
    lines += ['', 'One seed per width; negative high-frequency residual changes mean improvement (Lower is better). '
        'Per-object scores, noise diagnostics, six-view grids, previews, and provenance are in each numbered notebook and its data folder.']
    lines += ['', '## Absolute scores across the sweep', '',
        '| Experiment | Width | Text-image PSNR (Higher is better), dB (Higher is better) | Six-view PSNR (Higher is better), dB (Higher is better) | Final-image PSNR (Higher is better), dB (Higher is better) | Physical foreground PSNR (Higher is better), dB (Higher is better) |',
        '|---|---:|---:|---:|---:|---:|']
    for number in [state['baseline']] + [row['number'] for row in state['runs'] if row['status']=='complete']:
        values=json.loads((data/str(number)/'metrics.json').read_text())
        config=json.loads((data/str(number)/'provenance.json').read_text())['config']
        means=[sum(row[key] for row in values.values())/len(values) for key in (*IMAGE_METRICS,'cycle_foreground_psnr')]
        lines.append(f'| [{number}](../../{number:06d}.ipynb) | {config["width"]} | '+' | '.join(f'{value:.2f}' for value in means)+' |')
    if state.get('interpretation'):
        lines += ['',state['interpretation']]
    (summary/'summary.md').write_text('\n'.join(lines)+'\n')


def execute_child(path):
    """The child process owns and cleanly closes its Jupyter kernel."""
    from nbclient import NotebookClient
    n=nbformat.read(path,4);original=path.read_bytes()
    try:
        NotebookClient(n,timeout=3600,kernel_name='python3').execute(cwd=str(path.parent))
    finally:
        if path.read_bytes()!=original:
            raise RuntimeError('Notebook changed during execution; refusing to overwrite edits')
        nbformat.write(n,path)


def sweep(root,hard_deadline):
    torch.set_num_threads(2)
    data=root/'radiance-fields-experiments/data'
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    state=dict(status='running',started_utc=datetime.fromtimestamp(hard_deadline-3600,timezone.utc).isoformat(),
        controller_started_utc=datetime.now(timezone.utc).isoformat(),
        hard_deadline_utc=datetime.fromtimestamp(hard_deadline,timezone.utc).isoformat(),
        hard_deadline_epoch=hard_deadline,training_deadline_epoch=hard_deadline-120,
        stop_policy=dict(image_gain_db=0.5,physical_gain_db=0.2,consecutive_weak_runs=2),
        baseline=2,source_commit=source_commit,pid=os.getpid(),runs=[])
    write_summary(data,state)
    parent=2;reference=Config(**json.loads((data/'2/provenance.json').read_text())['config'])
    active={};finished=threading.Event()
    def stop_processes():
        process=active.get('process')
        if process is None or process.poll() is not None:
            return
        kernel_file=active.get('kernel_file')
        if kernel_file and kernel_file.exists():
            try: os.kill(json.loads(kernel_file.read_text())['pid'],signal.SIGTERM)
            except (OSError,ValueError,KeyError): pass
        if process and process.poll() is None:
            process.terminate()
    def watchdog():
        while not finished.wait(0.5):
            if time.time() >= hard_deadline:
                stop_processes()
                return
    threading.Thread(target=watchdog,daemon=True).start()
    try:
        while True:
            remaining=state['training_deadline_epoch']-time.time()
            last=state['runs'][-1]['elapsed_seconds'] if state['runs'] else 240
            expected=max(300,last*1.5+60)
            if remaining < expected:
                state['stop_reason']='time_budget: insufficient remaining time for another complete matched run'
                break
            if diminishing_returns(state['runs']):
                state['stop_reason']='diminishing_returns: two successive weak image and physical gains'
                break
            config=next_config(reference)
            number=max(int(p.stem) for p in (root/'radiance-fields-experiments').glob('*.ipynb'))+1
            needed=parameter_counts(config)['total']*4*4*6*1.2
            import shutil
            if shutil.disk_usage(data).free < needed+1024**3:
                state['stop_reason']='storage_budget: preserve room for completed checkpoints and reports'
                break
            path=create_notebook(root,number,parent,config,reference,source_commit)
            out=data/str(number);out.mkdir(parents=True,exist_ok=True)
            log_path=out/'runs/execution.log';log_path.parent.mkdir(parents=True,exist_ok=True)
            started=time.time()
            pending=dict(number=number,parent=parent,width=config.width,parameters=parameter_counts(config),status='running',started_epoch=started)
            state['runs'].append(pending);write_summary(data,state)
            environment=dict(os.environ,MPLBACKEND='Agg',RADIANCE_TRAINING_DEADLINE=str(state['training_deadline_epoch']))
            with log_path.open('w') as log:
                command=[sys.executable,'-m','radiance_cycle.capacity_sweep','--child',str(path)]
                process=subprocess.Popen(command,cwd=root,env=environment,stdout=log,stderr=subprocess.STDOUT)
                active.update(process=process,kernel_file=out/f'runs/width{config.width}/kernel.json')
                while process.poll() is None:
                    if time.time() >= state['training_deadline_epoch']+10:
                        stop_processes()
                    time.sleep(1)
            elapsed=time.time()-started
            if process.returncode!=0:
                pending.update(status='deadline' if time.time()>=state['training_deadline_epoch'] else 'failed',elapsed_seconds=elapsed)
                n=nbformat.read(path,4)
                n.metadata['radiance_experiment']['status']=pending['status']
                n.cells.append(nbformat.v4.new_markdown_cell('## Run stopped\n\n'+
                    ('The sweep time budget ended. Partial training state is retained when available; no final scores are claimed.'
                     if pending['status']=='deadline' else 'Execution failed. Inspect the local execution log; no final scores are claimed.')))
                nbformat.write(n,path)
                state['stop_reason']=pending['status'];write_summary(data,state)
                break
            row=finish_notebook(root,number,parent,config,reference,source_commit,elapsed)
            state['runs'][-1]=row;write_summary(data,state)
            print(json.dumps(row),flush=True)
            # Export just this completed version, preserving other notebooks' edits and caches.
            sys.path.insert(0,str(root/'scripts'))
            from build_notebooks import build
            build(root,only=(str(path.relative_to(root)),))
            parent=number;reference=config
        state['status']='failed' if state.get('stop_reason')=='failed' else 'complete'
        state['finished_utc']=datetime.now(timezone.utc).isoformat();write_summary(data,state)
        print('SWEEP_STOP',state['stop_reason'],flush=True)
    finally:
        finished.set();stop_processes()



def create_training_notebook(root,number,width,lr,factor,source_commit):
    parent={104:3,148:4}[width]
    config=Config(**json.loads((root/f'radiance-fields-experiments/data/{parent}/provenance.json').read_text())['config'])
    path=create_notebook(root,number,parent,config,config,source_commit)
    n=nbformat.read(path,4)
    n.cells[0].source=f'''# Radiance fields · experiment {number} — width {width}, LR {lr:g}, {factor}× training

Test whether the large model's earlier failure improves with **learning rate {lr:g}** and **{factor}× stage-training updates**. Compare against the same-sized original [experiment {parent}]({parent:06d}.ipynb): pretraining LR 0.002, full-chain LR 0.0002, and 1,750 steps in each of three phases. Model structure, GELU, data, seed policy, loss weights, and gradient clipping remain fixed. The direct coordinate-field comparator is reused unchanged, not refitted.

This is one cell of a bounded learning-rate/training-budget sweep, with a one-hour deadline. All support files live under `data/{number}/`. One seed per recipe does not establish uncertainty or generalization.'''
    for c in n.cells:
        if c.cell_type!='code':continue
        s=c.source
        for key in ('EACH_STAGE_PRETRAIN_STEPS','FULL_CHAIN_FINETUNE_STEPS','EXTRA_FULL_CHAIN_STEPS'):
            s=s.replace(f'{key} = 1750',f'{key} = {1750*factor}')
        s=s.replace('assert SCHEDULE == reference_record[\'schedule\']',"assert COORD_TEXT_TO_FIELD_STEPS == reference_record['schedule']['coordinate_text_to_field']")
        s=s.replace('cycle_seed=731566, direct_seed=731565,',
            f'cycle_seed=731566, direct_seed=731565, pretrain_lr={lr!r}, joint_lr={lr*0.1!r}, step_factor={factor}, direct_reference_experiment={parent},')
        c.source=s
    n.cells[1].source+=f'''\nPRETRAIN_LR = {lr!r}
JOINT_LR = PRETRAIN_LR * 0.1
TRAINING_FACTOR = {factor}
BASE_LABEL = 'Exp {parent}: LR 0.002, 1×'
RUN_LABEL = 'Exp {number}: LR {lr:g}, {factor}×'
'''
    # The deadline/label constants are defined in setup before any training calls.
    n.cells[2].source=f'''## Architecture and training controls

[Open model details](data/{number}/model-details.html) for the unchanged width-{width} model. Both compared networks have the same parameter count.

| Control | Original reference | This recipe |
|---|---:|---:|
| Each-stage pretraining learning rate | 0.002 | {lr:g} |
| Full-chain / continuation learning rate | 0.0002 | {lr*0.1:g} |
| Each-stage pretraining updates | 1,750 | {1750*factor:,} |
| Full-chain fine-tuning updates | 1,750 | {1750*factor:,} |
| Additional full-chain updates | 1,750 | {1750*factor:,} |

Pretraining updates all five stages on clean target inputs. Fine-tuning uses predicted intermediates plus the same 0.5 × teacher-input losses, restarting Adam at the listed full-chain rate. Continuation preserves Adam moments and that rate. Image→field means image→six views→field. The final text output is an embedding.'''
    n.cells[7].source=f'''## Train the width-{width} chain

Fit from the same initialization seed with the declared learning rate and update counts. The reference direct-field comparator stays fixed, isolating the chain-training change. Reporting keeps first/final phase checkpoints and the 1,750-step midpoint in doubled runs. Cached results require identical recipe/data metadata; `RETRAIN=True` rebuilds this experiment only.'''
    n.cells[8].source='''# Keep the direct-field baseline fixed while varying only chain training.
import shutil
direct_path = RUN / 'direct.pt'
if not direct_path.exists():
    shutil.copy2(LOCKED_RUN / 'direct.pt',direct_path)
direct_fields = reference_fields
direct_history = reference_direct['history']
print('Reused reference coordinate-field comparator:', direct_history[-1])'''
    n.cells[9].source=n.cells[9].source.replace('report_every=1750,','lr=PRETRAIN_LR, report_every=1750,')
    n.cells[10].source+='''\ncompleted_state = torch.load(final_dir / 'training.pt',weights_only=True)
assert completed_state['optimizer']['param_groups'][0]['lr'] == JOINT_LR
assert all(int(value['step']) == FULL_CHAIN_FINETUNE_STEPS+EXTRA_FULL_CHAIN_STEPS
           for value in completed_state['optimizer']['state'].values())
'''
    for c in n.cells:
        if c.cell_type=='code':
            c.source=c.source.replace("multiview_preview(reference_model,model,data,RUN / 'six-view-comparison.png')", "multiview_preview(reference_model,model,data,RUN / 'six-view-comparison.png', reference_label=BASE_LABEL, comparison_label=RUN_LABEL)")
            c.source=c.source.replace("capacity_preview(reference_model,model,data,RUN / 'capacity-comparison.png')", "capacity_preview(reference_model,model,data,RUN / 'capacity-comparison.png', reference_label=BASE_LABEL, comparison_label=RUN_LABEL)")
            c.source=c.source.replace(f"label='Experiment {parent}: width {width}'",'label=BASE_LABEL')
            c.source=c.source.replace(f"label='Experiment {number}: width {width}'",'label=RUN_LABEL')
            compile(c.source,'<training-sweep-notebook>','exec')
    n.cells[11].source='''## Image → six views

Show the mesh targets and both same-size recipes explicitly, with the full 2×3 camera grid. The labels distinguish learning rates and update budgets. Every PSNR (Higher is better) score uses dB (Higher is better).'''
    nbformat.write(n,path)
    return path,config,parent


def training_summary(data,state):
    folder=data/'training-sweep';folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/'summary.json',state)
    lines=['# Learning-rate and training-budget sweep','',
        f"Started: {state['started_utc']}. Hard deadline: {state['hard_deadline_utc']}.",
        f"Status: **{state['status']}**; {state.get('stop_reason','running')}.",'',
        'The two factors are pretraining/full-chain learning-rate scale and the number of chain updates. '
        'Direct-field fits, model sizes, targets, GELU, seeds, and loss weights remain fixed within each width. '
        'One seeded fit per condition; not a repeated-seed or unseen-object benchmark.','',
        '| Exp | Width | Pretrain LR | Joint LR | Phase steps | Mean image PSNR (Higher is better), dB (Higher is better) | Final-image PSNR (Higher is better), dB (Higher is better) | Physical foreground PSNR (Higher is better), dB (Higher is better) | Status |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for number in (2,3,4):
        values=json.loads((data/str(number)/'metrics.json').read_text())
        means={key:sum(v[key] for v in values.values())/len(values) for key in (*IMAGE_METRICS,'cycle_foreground_psnr')}
        width=json.loads((data/str(number)/'provenance.json').read_text())['config']['width']
        lines.append(f"| [{number}](../../{number:06d}.ipynb) | {width} | 0.002 | 0.0002 | 1750 | {sum(means[k] for k in IMAGE_METRICS)/3:.2f} | {means['last_image_psnr']:.2f} | {means['cycle_foreground_psnr']:.2f} | reference |")
    for row in state['runs']:
        lines.append(f"| [{row['number']}](../../{row['number']:06d}.ipynb) | {row['width']} | {row['lr']:g} | {row['lr']*0.1:g} | {1750*row['factor']} | "
            f"{row.get('mean_image_score',float('nan')):.2f} | {row.get('final_image_score',float('nan')):.2f} | {row.get('physical_score',float('nan')):.2f} | {row['status']} |")
    (folder/'summary.md').write_text('\n'.join(lines)+'\n')


def training_sweep(root,hard_deadline,extra_recipe=None):
    torch.set_num_threads(2)
    data=root/'radiance-fields-experiments/data'
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    state=dict(status='running',started_utc=datetime.fromtimestamp(hard_deadline-3600,timezone.utc).isoformat(),
        hard_deadline_utc=datetime.fromtimestamp(hard_deadline,timezone.utc).isoformat(),hard_deadline_epoch=hard_deadline,
        training_deadline_epoch=hard_deadline-120,pid=os.getpid(),runs=[],source_commit=commit,
        design='104: half/quarter LR at 1x; original LR at 2x; then best lower LR at width148 and combined 2x budgets when time permits')
    if extra_recipe is not None:
        state=json.loads((data/'training-sweep/summary.json').read_text())
        if state['status']=='running':
            raise RuntimeError('The previous training sweep is still marked running; verify its process before resuming')
        if state['hard_deadline_epoch'] != hard_deadline:
            raise ValueError('An extra condition must retain the original hard deadline')
        state['previous_stop']=dict(reason=state.get('stop_reason'),finished_utc=state.get('finished_utc'))
        state['status']='running'
        state['pid']=os.getpid()
        state['stop_reason']='additional matched condition running'
        state['extra_started_utc']=datetime.now(timezone.utc).isoformat()
        state.pop('finished_utc',None)
        state['additional_condition']=dict(width=extra_recipe[0],lr=extra_recipe[1],factor=extra_recipe[2],
            reason='Use remaining budget for a second matched LR at width148 if a doubled-budget condition cannot fit')
    training_summary(data,state)
    active={};finished=threading.Event()
    def stop_processes():
        process=active.get('process')
        if process is None or process.poll() is not None:return
        file=active.get('kernel_file')
        if file and file.exists():
            try:os.kill(json.loads(file.read_text())['pid'],signal.SIGTERM)
            except (OSError,ValueError,KeyError):pass
        process.terminate()
    def watchdog():
        while not finished.wait(0.5):
            if time.time()>=hard_deadline:stop_processes();return
    threading.Thread(target=watchdog,daemon=True).start()
    try:
        for index in range(1 if extra_recipe is not None else 6):
            if extra_recipe is not None:
                width,lr,factor=extra_recipe
            elif index<3:
                width,lr,factor=((104,0.001,1),(104,0.0005,1),(104,0.002,2))[index]
            else:
                screens=[row for row in state['runs'] if row['width']==104 and row['factor']==1 and row['status']=='complete']
                best=max(screens,key=lambda row:row['mean_image_score'])
                width,factor=((148,1),(104,2),(148,2))[index-3];lr=best['lr']
            samples=[row['elapsed_seconds']/row['factor']/(row['width']/104)**1.2 for row in state['runs'] if row['status']=='complete']
            base=sum(samples)/len(samples) if samples else 320
            estimate=base*factor*(width/104)**1.2*1.1+30
            if time.time()+estimate>=state['training_deadline_epoch']:
                state['stop_reason']='time_budget: next complete recipe is predicted not to fit';break
            import shutil
            config=Config(image_side=64,field_side=32,tokens=8,width=width,heads=4,blocks=2)
            if shutil.disk_usage(data).free<parameter_counts(config)['total']*4*4*9*1.2+1024**3:
                state['stop_reason']='storage_budget';break
            number=max(int(p.stem) for p in (root/'radiance-fields-experiments').glob('*.ipynb'))+1
            path,config,parent=create_training_notebook(root,number,width,lr,factor,commit)
            out=data/str(number);out.mkdir(parents=True,exist_ok=True)
            log_path=out/'runs/execution.log';log_path.parent.mkdir(parents=True,exist_ok=True)
            start=time.time();pending=dict(number=number,parent=parent,width=width,lr=lr,factor=factor,status='running',started_epoch=start)
            state['runs'].append(pending);training_summary(data,state)
            environment=dict(os.environ,MPLBACKEND='Agg',RADIANCE_TRAINING_DEADLINE=str(state['training_deadline_epoch']))
            with log_path.open('w') as log:
                process=subprocess.Popen([sys.executable,'-m','radiance_cycle.capacity_sweep','--child',str(path)],
                    cwd=root,env=environment,stdout=log,stderr=subprocess.STDOUT)
                active.update(process=process,kernel_file=out/f'runs/width{width}/kernel.json')
                while process.poll() is None:
                    if time.time()>=state['training_deadline_epoch']+10:stop_processes()
                    time.sleep(1)
            elapsed=time.time()-start
            if process.returncode!=0:
                pending.update(status='deadline' if time.time()>=state['training_deadline_epoch'] else 'failed',elapsed_seconds=elapsed)
                n=nbformat.read(path,4);n.metadata['radiance_experiment']['status']=pending['status']
                n.cells.append(nbformat.v4.new_markdown_cell('## Run stopped\n\n'+pending['status']+'. Partial states are local; no final scores are claimed.'))
                nbformat.write(n,path);state['stop_reason']=pending['status'];break
            schedule=dict(coordinate_text_to_field=3000,each_stage_pretrain=1750*factor,full_chain_finetune=1750*factor,extra_full_chain=1750*factor)
            description=f'Same width {width}, data, seed and losses. Pretraining LR {lr:g}, joint LR {lr*0.1:g}; {factor}× stage updates. Direct-field comparator reused unchanged.'
            row=finish_notebook(root,number,parent,config,config,commit,elapsed,schedule=schedule,description=description)
            metrics=json.loads((out/'metrics.json').read_text())
            means={key:sum(v[key] for v in metrics.values())/len(metrics) for key in (*IMAGE_METRICS,'cycle_foreground_psnr')}
            row.update(lr=lr,factor=factor,mean_image_score=sum(means[k] for k in IMAGE_METRICS)/3,
                       final_image_score=means['last_image_psnr'],physical_score=means['cycle_foreground_psnr'])
            state['runs'][-1]=row;training_summary(data,state);print(json.dumps(row),flush=True)
            sys.path.insert(0,str(root/'scripts'));from build_notebooks import build
            build(root,only=(str(path.relative_to(root)),))
        else:state['stop_reason']=('completed budget-adaptive additional condition' if extra_recipe is not None
            else 'completed planned learning-rate and training-budget conditions')
        state['status']='failed' if state.get('stop_reason')=='failed' else 'complete'
        state['finished_utc']=datetime.now(timezone.utc).isoformat();training_summary(data,state)
        print('TRAINING_SWEEP_STOP',state['stop_reason'],flush=True)
    finally:finished.set();stop_processes()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hard-deadline',type=float)
    parser.add_argument('--child',type=Path)
    parser.add_argument('--training-sweep',action='store_true')
    parser.add_argument('--training-extra',nargs=3,type=float,metavar=('WIDTH','LR','FACTOR'))
    args=parser.parse_args()
    if args.child:
        execute_child(args.child)
    else:
        if args.hard_deadline is None: parser.error('--hard-deadline is required')
        root=Path(__file__).resolve().parents[3]
        if args.training_extra:
            width,lr,factor=args.training_extra
            if width not in (104,148) or lr<=0 or factor not in (1,2):
                parser.error('Extra training condition requires width 104/148, positive LR, and factor 1/2')
            training_sweep(root,args.hard_deadline,extra_recipe=(int(width),lr,int(factor)))
        else:
            runner=training_sweep if args.training_sweep else sweep
            runner(root,args.hard_deadline)


if __name__=='__main__':
    main()
