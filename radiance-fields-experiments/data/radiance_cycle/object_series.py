"""Sequential one-object additions with a fixed physical-render error limit."""
from pathlib import Path
from dataclasses import asdict
import argparse
import hashlib
import json
import math
import os
import signal
from datetime import datetime, timezone
import subprocess
import sys
import time
import nbformat
import torch
from .reporting import write_json

PROMPT_DROPOUT = 0.01

# Explicit, pinned local assets; order is declared before training.
OBJECT_ORDER = ('bench_vise', 'espresso_machine', 'kick_scooter', 'cash_register', 'benchtop_monocular_laboratory_microscope', 'metronome', 'pedal_trash_bin', 'food_processor', 'drawer_cabinet', 'wheelchair', 'vacuum_cleaner', 'binoculars', 'internet_router', 'laptop_clamshell', 'stove_top')
ERROR_KEY = 'physical_novel_foreground_rmse'


def physical_quality_gate(baseline_noise, candidate_noise, anchors=None, tolerance=0.15, *, require_per_object=True):
    """Compare linear RGB error, never percentages of logarithmic dB scores."""
    if not 0 <= tolerance < 1 or not baseline_noise or not candidate_noise:
        raise ValueError('Need nonempty results and a fractional error tolerance')
    original = {name: row[ERROR_KEY] for name, row in baseline_noise.items()}
    retained = dict(original if anchors is None else anchors)
    if not set(retained).issubset(candidate_noise):
        raise ValueError('A candidate is missing previously retained objects')
    for value in (*original.values(), *retained.values(), *(r[ERROR_KEY] for r in candidate_noise.values())):
        if not math.isfinite(value) or value <= 0:
            raise ValueError('Physical foreground errors must be finite and positive')
    # Existing objects use their own reference. New objects use the highest
    # original error for their individual comparison.
    new_anchor = max(original.values())
    rows = {name: dict(rmse=row[ERROR_KEY], anchor=retained.get(name, new_anchor),
                      limit=retained.get(name, new_anchor)*(1+tolerance),
                      ratio=row[ERROR_KEY]/retained.get(name, new_anchor))
            for name, row in candidate_noise.items()}
    failures = [name for name, row in rows.items() if row['rmse'] > row['limit'] and not math.isclose(row['rmse'],row['limit'],rel_tol=1e-12)]
    original_mean = sum(original.values())/len(original)
    candidate_mean = sum(row[ERROR_KEY] for row in candidate_noise.values())/len(candidate_noise)
    mean_limit = original_mean*(1+tolerance)
    mean_pass = candidate_mean <= mean_limit or math.isclose(candidate_mean,mean_limit,rel_tol=1e-12)
    passed = mean_pass and (not require_per_object or not failures)
    return dict(passed=passed, tolerance=tolerance, metric=ERROR_KEY, direction='Lower is better',
                objects=rows, failed_objects=failures, mean_rmse=candidate_mean,
                baseline_mean_rmse=original_mean, mean_limit=original_mean*(1+tolerance),
                mean_passed=mean_pass, per_object_required=require_per_object,
                allowed_psnr_loss_db=20*math.log10(1+tolerance))


def expanded_targets(root, config, artifacts, extra_objects, parent_experiment=None):
    """Preserve every existing target tensor exactly; append new targets."""
    from .data import build_dataset
    root, artifacts = Path(root), Path(artifacts)
    path = artifacts / 'runs' / f'width{config.width}' / 'dataset.pt'
    if path.exists():
        saved = torch.load(path, weights_only=True)
        if saved['config'] != asdict(config) or saved['extra_objects'] != list(extra_objects):
            raise ValueError('Cached dataset belongs to a different recipe')
        return {k:v for k,v in saved.items() if k not in ('version','config','extra_objects')}
    baseline = None
    parent = int(artifacts.name) - 1 if parent_experiment is None else parent_experiment
    previous_provenance = artifacts.parent / str(parent) / 'provenance.json'
    previous_width = json.loads(previous_provenance.read_text())['config']['width'] if previous_provenance.exists() else 104
    previous_path = artifacts.parent / str(parent) / 'runs' / f'width{previous_width}' / 'dataset.pt'
    if previous_path.exists():
        previous=torch.load(previous_path,weights_only=True)
        if previous.get('extra_objects') == list(extra_objects[:-1]):
            baseline=previous
    if baseline is None:
        baseline = torch.load(root/'radiance-fields-experiments/data/10/runs/width104/dataset.pt', weights_only=True)
    count=len(baseline['specs'])
    data = build_dataset(root, config, samples=640_000, offline=True, extra_objects=extra_objects)
    if [s['name'] for s in data['specs'][:count]] != [s['name'] for s in baseline['specs']]:
        raise ValueError('Existing object order changed')
    for key in ('text','image','multiview','field','heldout'):
        data[key][:count] = baseline[key]
        assert torch.equal(data[key][:count], baseline[key])
    data['specs'][:count] = baseline['specs']
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(version=1,config=asdict(config),extra_objects=list(extra_objects),**data),path)
    return data


def assess(root, artifacts, noise, study_folder="object-sweep"):
    folder = Path(root)/"radiance-fields-experiments/data"/study_folder
    snapshot = json.loads((folder/'baseline.json').read_text())
    gate = physical_quality_gate(snapshot['noise'],noise,snapshot['anchors'])
    write_json(Path(artifacts)/'quality-gate.json',gate)
    print('Physical voxel-render foreground RGB RMSE (Lower is better)')
    print('Object                     RMSE       Allowed maximum     Error ratio (Lower is better)')
    for name,row in gate['objects'].items():
        print(f"{name:24} {row['rmse']:.6f}       {row['limit']:.6f}            {row['ratio']:.3f}")
    print(f"Mean: {gate['mean_rmse']:.6f}; allowed maximum: {gate['mean_limit']:.6f}")
    print('PASS' if gate['passed'] else 'STOP: physical-render error exceeds the 15% allowance')
    return gate


def assess_prompt_variations(root, artifacts, model, data, prompts, gate, study_folder):
    """Require the original descriptions and held-out prompt groups to clear the same gate."""
    from .data import embed_prompt_variations
    from .experiment import noise_diagnostics

    folder = Path(root) / 'radiance-fields-experiments/data' / study_folder
    snapshot = json.loads((folder / 'baseline.json').read_text())
    held_out = embed_prompt_variations(prompts['held_out'], root)
    checks = [physical_quality_gate(snapshot['noise'],
                                    noise_diagnostics(model, dict(data, text=embeddings)),
                                    snapshot['anchors'])
              for embeddings in held_out]
    result = dict(gate, canonical_passed=gate['passed'], held_out=checks,
                  passed=gate['passed'] and all(check['passed'] for check in checks))
    write_json(Path(artifacts) / 'quality-gate.json', result)
    print('Held-out prompt quality:', ['PASS' if check['passed'] else 'FAIL' for check in checks])
    return result


def create_notebook(root, number, extra_objects, study_folder="object-sweep"):
    root=Path(root);base=root/'radiance-fields-experiments';data=base/'data'
    path=base/f'{number:06d}.ipynb';artifacts=data/str(number)
    if path.exists() or artifacts.exists():
        raise FileExistsError(f'Refusing to overwrite experiment {number}')
    n=nbformat.read(base/'000010.ipynb',4)
    assets=json.loads((data/'radiance_cycle/assets.json').read_text())['assets']
    names=['Car','Bench','Streetlamp']+[assets[key]['name'] for key in extra_objects]
    for c in n.cells:
        if c.cell_type=='code':c.outputs=[];c.execution_count=None
        c.source=c.source.replace('data/10/',f'data/{number}/').replace("ARTIFACTS = SUPPORT / '10'",f"ARTIFACTS = SUPPORT / '{number}'")
    n.cells[0].source=(f'# Radiance fields · experiment {number} — {len(names)} objects\n\n'
        'Text embedding → image → six views → radiance field → learned image → text embedding.\n\n'
        f"Objects: **{', '.join(names)}**. Width 104, GELU, and the training recipe remain fixed. "
        'One new object is added at a time; each fit starts from the same initialization seed. '
        'All previews show this model and mesh targets. This is one seeded training fit, not an unseen-object benchmark.')
    n.cells[1].source=n.cells[1].source.replace('from radiance_cycle.experiment import train_cycle', 'from radiance_cycle.experiment import train_direct, train_cycle')
    n.cells[1].source=n.cells[1].source.replace("print('Objects: Car, Bench, Streetlamp, Apple')",f"EXTRA_OBJECTS = {tuple(extra_objects)!r}\nprint('Objects: {', '.join(names)}')")
    n.cells[1].source+='\nfrom radiance_cycle.object_series import expanded_targets, assess\n'
    n.cells[4].source='## Targets and training\n\nKeep the four original targets bit-identical and append one new mesh teacher. Refit the coordinate/text field and chain at the declared step counts. Reuse only this notebook’s own completed checkpoints on later runs.'
    s=n.cells[5].source
    start=s.index("dataset_path = RUN / 'dataset.pt'");end=s.index('fig,axes=plt.subplots')
    s=s[:start]+'''data = expanded_targets(ROOT, CONFIG, ARTIFACTS, EXTRA_OBJECTS)
RECORD['dataset_sha256'] = hashlib.sha256((RUN / 'dataset.pt').read_bytes()).hexdigest()
direct_path = RUN / 'direct.pt'
if RETRAIN or not direct_path.exists():
    torch.manual_seed(731565)
    direct_model, direct_fields, direct_history = train_direct(data,CONFIG,steps=COORD_TEXT_TO_FIELD_STEPS,batch=192)
    torch.save(dict(config=asdict(CONFIG),field=direct_fields,history=direct_history,state=direct_model.state_dict()),direct_path)
else:
    direct_saved = torch.load(direct_path, weights_only=True)
    assert direct_saved['config'] == asdict(CONFIG)
    direct_fields = direct_saved['field']
''' + s[end:]
    s=s.replace('plt.subplots(1,4,figsize=(12,3))',"plt.subplots(1,len(data['specs']),figsize=(3*len(data['specs']),3))")
    n.cells[5].source=s
    n.cells[9].source=n.cells[9].source.replace('figsize=(10,11)',"figsize=(10,2.8*len(data['specs']))")
    n.cells[13].source=n.cells[13].source.replace('figsize=(13,10)',"figsize=(13,2.5*len(data['specs']))")
    n.cells.extend([nbformat.v4.new_markdown_cell('''## Physical voxel-render quality limit

Stop adding objects if any existing object's foreground RGB RMSE (Lower is better) exceeds 115% of its fixed anchor. The four-object baseline stays fixed throughout the series; newly accepted objects keep their first accepted errors as anchors. A new object's error must also stay within 115% of the worst original object's error, and the all-object mean within 115% of the original mean.

This compares linear RGB error, not a percentage of a logarithmic PSNR score. Physical voxel renders, not the learned image decoder, determine acceptance. Residual noise and visual previews remain separate checks.'''),nbformat.v4.new_code_cell('gate = assess(ROOT, ARTIFACTS, noise)')])
    n.metadata['radiance_experiment']=dict(number=number,locked=False,status='ready',object_count=len(names))
    n.metadata.pop('widgets',None)
    if study_folder != 'object-sweep':
        n.cells[1].source += f"\nfrom radiance_cycle.experiment import CheckpointPolicy\nSTUDY_FOLDER = {study_folder!r}\n"
        n.cells[5].source=n.cells[5].source.replace('report_every=1750, deadline=TRAINING_DEADLINE)',
            'report_every=1750, deadline=TRAINING_DEADLINE, checkpoint_policy=CheckpointPolicy.PHASE_ENDS)')
        n.cells[-1].source='gate = assess(ROOT, ARTIFACTS, noise, study_folder=STUDY_FOLDER)'
        n.metadata['radiance_experiment']['quality_study']=study_folder
    if number >= 30:
        n.cells[1].source += (
            '\nfrom radiance_cycle.data import expanded_prompt_variations, embed_prompt_variations\n'
            'from radiance_cycle.object_series import PROMPT_DROPOUT, assess_prompt_variations\n'
            'from radiance_cycle.reporting import save_prompt_set\n'
        )
        n.cells[4].source += (
            '\n\nTrain on alternate input phrasings and apply 1% embedding dropout. '
            'Use the same object targets and original output embedding for each phrasing.'
        )
        variant_setup = (
            "paraphrases = json.loads((SUPPORT / '30/regularized/paraphrases.json').read_text())\n"
            "prompts = expanded_prompt_variations(data['specs'], paraphrases)\n"
            "training_prompts = prompts['training'] + [prompts['training'][3]]\n"
            "data['text_variants'] = embed_prompt_variations(training_prompts, ROOT)\n"
            "RECORD['prompt_set'] = save_prompt_set(SUPPORT, prompts)\n"
        )
        n.cells[5].source = n.cells[5].source.replace("RECORD['dataset_sha256']", variant_setup + "RECORD['dataset_sha256']", 1)
        n.cells[5].source = n.cells[5].source.replace(
            'report_every=1750,', 'report_every=1750, text_dropout=PROMPT_DROPOUT,')
        n.cells[-1].source += f"\ngate = assess_prompt_variations(ROOT, ARTIFACTS, model, data, prompts, gate, {study_folder!r})"
    overview = next(cell for cell in n.cells if cell.source.startswith('## Pipeline outputs'))
    picture = next(cell for cell in n.cells if cell.source.startswith('preview(model,data,'))
    n.cells.remove(overview)
    n.cells.remove(picture)
    overview.source = (
        '## Final results\n\n'
        'Read each row from the source description to the known description retrieved by '
        'cosine similarity to the output embedding. The figure shows the per-object '
        'tensor shapes above the panels and uses the fitted descriptions for retrieval.'
    )
    picture.source = picture.source.replace('preview(model,data,', 'final_preview(model, data, ')
    picture.source = 'from radiance_cycle.final_preview import final_preview\n\n' + picture.source
    n.cells.extend([overview, picture])
    artifacts.mkdir()
    (artifacts/'runs/width104').mkdir(parents=True)
    template=json.loads((data/'10/provenance.json').read_text())
    prov={key:template[key] for key in ('config','schedule','activation','learning_rates','shared_model_sha256')}
    prov.update(number=number,extra_objects=list(extra_objects),cycle_seed=731566,direct_seed=731565,locked=False,
                baseline_experiment=10,quality_tolerance=0.15,training_step_factor=2)
    if number >= 30:
        prov['text_dropout'] = PROMPT_DROPOUT
    write_json(artifacts/'provenance.json',prov)
    nbformat.validate(n);nbformat.write(n,path)
    return path


def freeze_baseline(data):
    folder=data/'object-sweep';folder.mkdir(exist_ok=True)
    path=folder/'baseline.json'
    if path.exists():return json.loads(path.read_text())
    metrics=json.loads((data/'10/metrics.json').read_text())
    noise=json.loads((data/'10/noise.json').read_text())
    prov=json.loads((data/'10/provenance.json').read_text())
    if set(metrics) != set(noise) or len(noise)!=4:raise ValueError('Incomplete four-object baseline')
    checkpoint=data/'10'/prov['checkpoint']
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=prov['checkpoint_sha256']:
        raise ValueError('Baseline checkpoint hash mismatch')
    result=dict(experiment=10,checkpoint_sha256=prov['checkpoint_sha256'],dataset_sha256=prov['dataset_sha256'],
                noise=noise,metrics=metrics,anchors={name:row[ERROR_KEY] for name,row in noise.items()})
    write_json(path,result)
    return result


def summary(data,state):
    folder=data/state.get('study_folder','object-sweep');write_json(folder/'summary.json',state)
    lines=['# Object-count sweep','',f"Status: **{state['status']}**. {state.get('reason','')}",'',
           'Fixed four-object physical-render baseline; foreground RGB RMSE (Lower is better) may increase by at most 15%. '
           'One seed, unchanged width/LR/step counts. No unseen-object claim.','',
           '| Experiment | Objects | Mean foreground RMSE (Lower is better) | Limit (Lower is better) | Decision |',
           '|---|---:|---:|---:|---|']
    for row in state['runs']:
        g=row['gate'];lines.append(f"| [{row['number']}](../../{row['number']:06d}.ipynb) | {row['objects']} | {g['mean_rmse']:.6f} | {g['mean_limit']:.6f} | {'PASS' if g['passed'] else 'STOP'} |")
    (folder/'summary.md').write_text('\n'.join(lines)+'\n')


def add_deadline_controls(path):
    n=nbformat.read(path,4)
    setup=n.cells[1].source
    if 'RUN.mkdir(' not in setup:
        setup=setup.replace("RUN = ARTIFACTS / 'runs/width104'", "RUN = ARTIFACTS / 'runs/width104'\nRUN.mkdir(parents=True,exist_ok=True)")
    if 'TRAINING_DEADLINE =' not in setup:
        setup += "\nimport os, time\nlimit = os.environ.get('RADIANCE_TRAINING_DEADLINE')\nTRAINING_DEADLINE = float(limit) if limit else None\nwrite_json(RUN / 'kernel.json',dict(pid=os.getpid(),started=time.time()))\n"
    n.cells[1].source=setup
    for c in n.cells:
        if c.cell_type=='code':
            c.source=c.source.replace('seed=731566, report_every=1750)', 'seed=731566, report_every=1750, deadline=TRAINING_DEADLINE)')
            c.source=c.source.replace('steps=EXTRA_FULL_CHAIN_STEPS, report_every=1750)', 'steps=EXTRA_FULL_CHAIN_STEPS, report_every=1750, deadline=TRAINING_DEADLINE)')
            c.source=c.source.replace('steps=COORD_TEXT_TO_FIELD_STEPS)', 'steps=COORD_TEXT_TO_FIELD_STEPS,batch=192, deadline=TRAINING_DEADLINE)')
            c.source=c.source.replace('steps=COORD_TEXT_TO_FIELD_STEPS,batch=192)', 'steps=COORD_TEXT_TO_FIELD_STEPS,batch=192, deadline=TRAINING_DEADLINE)')
    nbformat.write(n,path)


def execute_version(root, number, hard_deadline, study_folder="object-sweep"):
    if time.time() >= hard_deadline-120:
        return 'deadline',0.0
    data=root/'radiance-fields-experiments/data';path=root/f'radiance-fields-experiments/{number:06d}.ipynb'
    add_deadline_controls(path)
    logdir=data/study_folder/'runs';logdir.mkdir(parents=True,exist_ok=True)
    soft_deadline=hard_deadline-120
    environment=dict(os.environ,MPLBACKEND='Agg',RADIANCE_TRAINING_DEADLINE=str(soft_deadline))
    started=time.time()
    def stop(process):
        kernel_file=data/str(number)/'runs/width104/kernel.json'
        if kernel_file.exists():
            try:os.kill(json.loads(kernel_file.read_text())['pid'],signal.SIGTERM)
            except (OSError,ValueError,KeyError):pass
        if process.poll() is None:process.terminate()
    with (logdir/f'{number}.log').open('w') as log:
        process=subprocess.Popen([sys.executable,'-m','radiance_cycle.capacity_sweep','--child',str(path)],
            cwd=root,env=environment,stdout=log,stderr=subprocess.STDOUT)
        while process.poll() is None:
            if time.time()>=hard_deadline-15:
                stop(process)
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.wait()
                break
            time.sleep(0.5)
    n=nbformat.read(path,4)
    status='complete' if process.returncode==0 else ('deadline' if time.time()>=soft_deadline else 'failed')
    n.metadata['radiance_experiment'].update(status=status,locked=status=='complete')
    nbformat.write(n,path)
    if time.time()<hard_deadline-5:
        sys.path.insert(0,str(root/'scripts'))
        from build_notebooks import build
        build(root,only=(str(path.relative_to(root)),))
    return status,time.time()-started


def run_series(root, hard_deadline, resume=False):
    root=Path(root);data=root/'radiance-fields-experiments/data';folder=data/'object-sweep';folder.mkdir(exist_ok=True)
    if resume:
        state=json.loads((folder/'summary.json').read_text())
        if state['hard_deadline_epoch'] != hard_deadline:
            raise ValueError('A resumed object sweep must retain the original hard deadline')
        if state['status'] != 'pool_exhausted' or any(not row['gate']['passed'] for row in state['runs']):
            raise ValueError('Resume only a completed, passing object pool; never cross a quality failure')
        snapshot=freeze_baseline(data)
        elapsed=state['runs'][-1]['elapsed_seconds'] if state['runs'] else state['baseline_elapsed_seconds']
        start_index=len(state['runs'])
        state.pop('finished_utc',None)
    else:
        if (folder/'summary.json').exists():
            raise FileExistsError('An object sweep already exists; do not overwrite an active or completed study')
        state=dict(status='baseline_running',runs=[],reason='Run experiment 10 before additions; no concurrent training.',
                   hard_deadline_epoch=hard_deadline,hard_deadline_utc=datetime.fromtimestamp(hard_deadline,timezone.utc).isoformat(),
                   started_utc=datetime.now(timezone.utc).isoformat())
        summary(data,state)
        status,elapsed=execute_version(root,10,hard_deadline)
        state['baseline_elapsed_seconds']=elapsed
        if status!='complete':
            state.update(status=status,reason='Four-object baseline did not complete; no additions started.');summary(data,state);return state
        snapshot=freeze_baseline(data)
        start_index=0
    state.update(status='running',reason='Add one object; stop at first gate failure.');summary(data,state)
    return run_additions(root,data,folder,state,snapshot,start_index,hard_deadline,elapsed)


def run_additions(root,data,folder,state,snapshot,start_index,hard_deadline,elapsed):
    for index in range(start_index,len(OBJECT_ORDER)):
        estimate=max(420,elapsed*1.2+60)
        if time.time()+estimate>=hard_deadline-120:
            state.update(status='time_limit',reason='A further complete addition is not predicted to fit the session deadline.');break
        import shutil
        needed = (400*1024**2 + 1024**3) if state.get('study_folder') else 2.5*1024**3
        if shutil.disk_usage(data).free < needed:
            state.update(status='storage_limit',reason='Preserve room for checkpoints and completed reports.');break
        number=11+index;extras=('apple',*OBJECT_ORDER[:index+1]);path=root/f'radiance-fields-experiments/{number:06d}.ipynb'
        if not path.exists():create_notebook(root,number,extras,study_folder=state.get('study_folder','object-sweep'))
        print(f'Start experiment {number}: {len(extras)+3} objects',flush=True)
        status,elapsed=execute_version(root,number,hard_deadline,study_folder=state.get('study_folder','object-sweep'))
        if status!='complete':
            state.update(status=status,reason=f'Experiment {number} did not complete; no further addition starts.');break
        gate=json.loads((data/str(number)/'quality-gate.json').read_text())
        state['runs'].append(dict(number=number,objects=len(extras)+3,gate=gate,elapsed_seconds=elapsed));summary(data,state)
        print(json.dumps(dict(number=number,gate=gate)),flush=True)
        if not gate['passed']:
            state.update(status='stopped',reason=f'First quality failure: experiment {number}; do not add more objects.',
                         last_accepted_experiment=number-1);break
        candidate=json.loads((data/str(number)/'noise.json').read_text())
        for name,row in candidate.items():snapshot['anchors'].setdefault(name,row[ERROR_KEY])
        write_json(folder/'baseline.json',snapshot)
    else:
        state.update(status='pool_exhausted',reason='All vetted optional objects passed; no quality boundary has been established.')
    state['finished_utc']=datetime.now(timezone.utc).isoformat();summary(data,state);return state


def continue_study(root, hard_deadline, started_epoch, study_number=2):
    """A separately authorized budget preserves the first study and its deadline."""
    if study_number not in (2, 3):
        raise ValueError('Unsupported continuation study')
    root=Path(root);data=root/'radiance-fields-experiments/data';previous=data/('object-sweep' if study_number == 2 else 'object-sweep-2')
    study_folder=f'object-sweep-{study_number}';folder=data/study_folder
    if folder.exists():raise FileExistsError('Refusing to overwrite a continuation study')
    prior=json.loads((previous/'summary.json').read_text())
    if prior['status'] not in ('time_limit','pool_exhausted') or any(not row['gate']['passed'] for row in prior['runs']):
        raise ValueError('Only continue a completed passing study; never cross a quality failure')
    if hard_deadline != started_epoch+(5400 if study_number == 2 else 7200):
        raise ValueError('The new session must keep its declared 90-minute budget')
    if time.time() >= hard_deadline-120:raise TimeoutError('New study budget is already expired')
    snapshot=json.loads((previous/'baseline.json').read_text())
    snapshot['initial_anchors']=dict(snapshot['anchors'])
    snapshot['continued_from_experiment']=prior['runs'][-1]['number']
    snapshot['previous_study_sha256']=hashlib.sha256((previous/'summary.json').read_bytes()).hexdigest()
    folder.mkdir();write_json(folder/'baseline.json',snapshot)
    state=dict(status='running',study_folder=study_folder,runs=[],previous_study=previous.name,
               continued_from_experiment=snapshot['continued_from_experiment'],
               previous_study_sha256=snapshot['previous_study_sha256'],
               started_utc=datetime.fromtimestamp(started_epoch,timezone.utc).isoformat(),
               hard_deadline_epoch=hard_deadline,hard_deadline_utc=datetime.fromtimestamp(hard_deadline,timezone.utc).isoformat(),
               reason='Separate authorized continuation; original anchors and completed study preserved.',
               checkpoint_policy='phase_ends')
    summary(data,state)
    return run_additions(root,data,folder,state,snapshot,snapshot['continued_from_experiment']-10,hard_deadline,prior['runs'][-1]['elapsed_seconds'])



def resume_continuation(root, hard_deadline, study_number=2):
    root=Path(root);data=root/'radiance-fields-experiments/data';folder=data/f'object-sweep-{study_number}'
    state=json.loads((folder/'summary.json').read_text())
    if state['hard_deadline_epoch'] != hard_deadline:
        raise ValueError('Resume must retain this session’s declared hard deadline')
    if state['status'] != 'pool_exhausted' or any(not row['gate']['passed'] for row in state['runs']):
        raise ValueError('Resume only a passing completed pool; never cross a quality failure')
    if time.time() >= hard_deadline-120:raise TimeoutError('Continuation budget is expired')
    prior=json.loads((data/state['previous_study']/'summary.json').read_text())
    if hashlib.sha256((data/state['previous_study']/'summary.json').read_bytes()).hexdigest()!=state['previous_study_sha256']:
        raise ValueError('Previous study changed after the continuation began')
    snapshot=json.loads((folder/'baseline.json').read_text())
    elapsed=state['runs'][-1]['elapsed_seconds'] if state['runs'] else prior['runs'][-1]['elapsed_seconds']
    start_index=state['continued_from_experiment']-10+len(state['runs'])
    state.pop('finished_utc',None);state.update(status='running',reason='Continue the declared object order with the unchanged session deadline.')
    summary(data,state)
    return run_additions(root,data,folder,state,snapshot,start_index,hard_deadline,elapsed)



if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--hard-deadline',type=float)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--continue-study',type=int)
    parser.add_argument('--started-epoch',type=float)
    args=parser.parse_args();root=Path(__file__).resolve().parents[3]
    if args.continue_study:
        if args.hard_deadline is None or args.started_epoch is None:parser.error('Continuation needs --hard-deadline and --started-epoch')
        if args.resume:resume_continuation(root,args.hard_deadline,args.continue_study)
        else:continue_study(root,args.hard_deadline,args.started_epoch,args.continue_study)
    elif args.run:
        if args.hard_deadline is None:parser.error('--hard-deadline is required')
        run_series(root,args.hard_deadline,resume=args.resume)
    else:create_notebook(root,11,('apple','bench_vise'))
