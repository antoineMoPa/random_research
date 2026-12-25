"""Run registered compact-model trials sequentially on the host GPU."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from compact_latent import EXPERIMENT
from compact_latent_progress import summary, window_file
from novel_view import BASELINE, pipeline, write_json
from experiment_retention import prune_compact_checkpoints


def read(path):
    return json.loads(path.read_text())


def run(script, args, log):
    print(f'{script} {" ".join(map(str,args))}',flush=True)
    environment=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',MPLCONFIGDIR='/tmp/mpl-compact')
    with log.open('a',buffering=1) as output:
        return subprocess.run([sys.executable,str(Path(__file__).with_name(script)),*map(str,args)],
                              stdout=output,stderr=subprocess.STDOUT,env=environment).returncode


def record(stage, **fields):
    path=window_file()
    window=read(path)
    entry=next((entry for entry in window['experiments'] if entry['stage']==stage),None)
    if entry is None:
        entry={'stage':stage}
        window['experiments'].append(entry)
    entry.update(fields)
    if fields.get('status')=='training':
        window['current_stage']=stage
    write_json(path,window)
    summary()


def evaluate_parent(stage):
    benchmark=read(EXPERIMENT/f'stage-{stage}-benchmark.json')
    reference=read(EXPERIMENT/'stage-9-benchmark.json')
    changes=[]
    for cohort in ('held_out','fresh'):
        comparison=benchmark['cohorts'][cohort]
        prior=reference['cohorts'][cohort]
        for route in ('single','three_real','six_real','field','single_noncanonical'):
            changes.append(comparison['summary'][route]['iou']-prior['summary'][route]['iou'])
        for route in ('image','field'):
            changes.append(comparison['views'][route]['silhouette_iou']-prior['views'][route]['silhouette_iou'])
    # Include the weakest retained route to keep a gains-only mean from
    # choosing an experimental parent with a broken input path.
    return min(changes)+sum(changes)/len(changes)


def find_parent(target):
    if isinstance(target,int):
        return target
    if target=='active':
        return read(BASELINE/'provenance.json').get('compact_model',{}).get('stage',9)
    if isinstance(target,dict):
        stage=target['training_parent_of']
        recipe=read(EXPERIMENT/f'stage-{stage}-recipe.json')
        name=Path(recipe['warm_start']['path']).stem
        return int(name.split('-')[1])
    candidates=[stage for stage in target if (EXPERIMENT/f'stage-{stage}-benchmark.json').exists()
                  and (EXPERIMENT/f'stage-{stage}-inference.pt').exists()]
    return max(candidates,key=evaluate_parent) if candidates else 9


def execute(trial, deadline):
    stage=trial['stage']
    parent=find_parent(trial['parent'])
    log=EXPERIMENT/f'stage-{stage}-window.log'
    inference=EXPERIMENT/f'stage-{stage}-inference.pt'
    slack=trial.get("finalize_slack_seconds",420)
    if deadline-time.time()<max(480,slack+60):
        return False
    train_deadline=deadline-slack
    parent_path=EXPERIMENT/f'stage-{parent}-inference.pt'
    if not parent_path.exists():
        raise FileNotFoundError(parent_path)
    record(stage,description=trial['description'],steps=trial['steps'],status='training',parent_stage=parent)
    args=[stage,'--steps',trial['steps'],'--batch-size',3,'--rate',trial['rate'],
          '--start-from',parent_path,'--deadline',train_deadline,*trial['options']]
    result=run('compact_latent_train.py',args,log)
    if result:
        record(stage,status='training stopped',exit_code=result,log=log.name)
        return False
    record(stage,status='evaluating')
    result=run('compact_latent_progress.py',[stage,'finalize'],log)
    if result:
        record(stage,status='evaluation stopped',exit_code=result,log=log.name)
        return False
    report=EXPERIMENT/f'stage-{stage}-standard/provenance.json'
    if read(report)['checkpoint_sha256']==pipeline.training.digest(inference):
        (EXPERIMENT/f'stage-{stage}.pt').unlink()
    return True


def main(after, through):
    window=read(window_file())
    deadline=datetime.fromisoformat(window['deadline']).timestamp()
    print(f'Waiting for stage {after} evaluation',flush=True)
    while not any(entry['stage']==after and entry['status']=='evaluated'
                  for entry in read(window_file())['experiments']):
        if time.time()>=deadline:
            return
        time.sleep(20)
    for trial in read(window_file())['plan']:
        if not after<trial['stage']<=through:
            continue
        if any(entry['stage']==trial['stage'] and entry['status']=='evaluated'
               for entry in read(window_file())['experiments']):
            continue
        if not execute(trial,deadline):
            return
    # Prune only when all registered trials have completed, since future trials
    # may select older candidates by their benchmark scores.
    if all(any(entry["stage"] == trial["stage"] and entry["status"] == "evaluated"
               for entry in read(window_file())["experiments"])
           for trial in read(window_file())["plan"]):
        print("Pruned", prune_compact_checkpoints(EXPERIMENT, keep=(9,)), flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after',type=int,required=True)
    parser.add_argument('--through',type=int,required=True)
    args=parser.parse_args()
    main(args.after,args.through)
