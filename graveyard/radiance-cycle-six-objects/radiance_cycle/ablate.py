"""Run three cumulative tweaks sequentially against one saved baseline."""
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .core import BACKGROUND,Config,Cycle,render_field
from .experiment import evaluate,psnr,train_cycle


@torch.no_grad()
def measure(model,data,direct):
    metrics=evaluate(model,data,direct)
    outputs=model(data['text'])
    cosine=F.cosine_similarity(outputs['image_to_text'][:,None,:],data['text'][None,:,:],dim=-1)
    nearest=cosine.argmax(1)
    for i,spec in enumerate(data['specs']):
        row=metrics[spec['name']]
        row['retrieved_description']=data['specs'][int(nearest[i])]['name']
        row['retrieval_correct']=bool(nearest[i]==i)
        for stage,target,key in [('text_to_image','image','first_image_fg_psnr'),
                                 ('field_to_image','image','last_image_fg_psnr'),
                                 ('image_to_multiview','multiview','six_view_fg_psnr')]:
            mask=(data[target][i]-data[target].new_tensor(BACKGROUND)).abs().amax(-1)>1e-5
            row[key]=psnr(outputs[stage][i][mask],data[target][i][mask])
    return metrics


def averages(metrics):
    keys=['first_image_psnr','last_image_psnr','last_image_fg_psnr','six_view_psnr',
          'cycle_novel_camera_psnr','cycle_foreground_psnr','embedding_cosine']
    return {key:sum(row[key] for row in metrics.values())/len(metrics) for key in keys}


def write_notes(path,state):
    settings=state['settings']
    text='''# Radiance-cycle sequential experiment observations

Three cumulative changes, run one after another. Every run starts from fresh weights; no run initializes from its predecessor. All five transitions train jointly from step 1, using the same cached six-object targets, image/field resolutions, full batch, model seed, CPU, thread count, Adam settings, and gradient clipping. The separate coordinate baseline is reused only for evaluation.

'''
    text+=f"- Steps per run: **{settings['steps']:,}**; learning rate: **{settings['lr']:g}**; seed: **{settings['seed']}**.\n"
    text+=f"- Image size: {settings['config']['image_side']}×{settings['config']['image_side']}; field: {settings['config']['field_side']}³; objects: six.\n"
    text+='- Logging every 500 steps; checkpoint snapshots at step 1 and the final step to limit disk use. All scalar histories remain available.\n'
    text+='- A: cycle weight **0.1**, original token configuration.\n- B: retain A, change to **64 tokens × 64 features** (4 heads, 2 blocks).\n- C: retain B, balance foreground/background in all three supervised image losses.\n'
    text+='- Foreground is any ground-truth pixel differing from the known background by more than 1e-5. C gives foreground and background equal influence within each object, then averages objects. Field, embedding, and image-cycle definitions otherwise stay unchanged.\n'
    text+='- These are cumulative, single-seed known-object fits. B changes token compression, attention computation, and parameter sharing; it is not a pure parameter-count increase. No normalization layers or functions are added.\n\n'
    text+='## Results\n\nAll PSNR values are dB, higher is better. Table values are arithmetic means of the six per-object metrics, so each object has equal weight. Foreground PSNR is restricted to source-object pixels. Loss values from C are not directly comparable to earlier image losses; evaluation metrics use identical definitions for all runs.\n\n'
    text+='| Run | Status | Parameters | Final image PSNR | Foreground image PSNR | Physical novel-camera PSNR | Physical foreground PSNR | Embedding cosine | Retrieval | Minutes |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    for row in state['runs']:
        if 'metrics' in row:
            m=averages(row['metrics']);correct=sum(v['retrieval_correct'] for v in row['metrics'].values())
            elapsed=f"{row['minutes']:.1f}" if 'minutes' in row else '—'
            text+=f"| {row['label']} | complete | {row['parameters']:,} | {m['last_image_psnr']:.2f} | {m['last_image_fg_psnr']:.2f} | {m['cycle_novel_camera_psnr']:.2f} | {m['cycle_foreground_psnr']:.2f} | {m['embedding_cosine']:.4f} | {correct}/6 | {elapsed} |\n"
        else:
            text+=f"| {row['label']} | {row['status']} | — | — | — | — | — | — | — | — |\n"
    completed=[row for row in state['runs'] if 'metrics' in row]
    for index,row in enumerate(completed):
        text+=f"\n## {row['label']}\n\n"
        text+=f"Artifacts: `{row['directory']}`. Tokens/width: {row['config']['tokens']}/{row['config']['width']}; cycle weight: {row['cycle_weight']}; foreground-balanced: {row['foreground_balanced']}.\n\n"
        text+='| Object | Final image PSNR | Foreground image PSNR | Physical field PSNR | Physical foreground PSNR | Embedding cosine | Retrieved description |\n|---|---:|---:|---:|---:|---:|---|\n'
        for name,m in row['metrics'].items():
            text+=f"| {name} | {m['last_image_psnr']:.2f} | {m['last_image_fg_psnr']:.2f} | {m['cycle_novel_camera_psnr']:.2f} | {m['cycle_foreground_psnr']:.2f} | {m['embedding_cosine']:.4f} | {m['retrieved_description']} |\n"
        if index:
            previous=averages(completed[index-1]['metrics']);current=averages(row['metrics'])
            text+=f"\nMeasured change from the preceding row: final image **{current['last_image_psnr']-previous['last_image_psnr']:+.2f} dB**, foreground image **{current['last_image_fg_psnr']-previous['last_image_fg_psnr']:+.2f} dB**, physical novel-camera render **{current['cycle_novel_camera_psnr']-previous['cycle_novel_camera_psnr']:+.2f} dB**, embedding cosine **{current['embedding_cosine']-previous['embedding_cosine']:+.4f}**.\n"
        if 'observation' in row:text+='\n'+row['observation']+'\n'
    output=Path(state['runs'][1]['directory']).parent
    if (output/'final-images.png').exists():
        text+='\n## Visual comparison\n\n'
        for name,label in [('final-images.png','Learned final images'),('physical-fields.png','Physical field renders')]:
            relative=os.path.relpath(output/name,path.parent)
            text+=f'![{label}]({relative})\n\n'
    text+='\n## Reproduction\n\n```sh\nPYTHONPATH=graveyard/radiance-cycle-six-objects MPLBACKEND=Agg .venv/bin/python -m radiance_cycle.ablate\n```\n\nThe baseline directory and optional step/LR overrides are exposed by `--help`. The notebook and its parameters are not modified by this runner. Final modules remain independently loadable.\n'
    path.write_text(text)



@torch.no_grad()
def render_comparison(state,data,output):
    import matplotlib.pyplot as plt
    output=Path(output)
    runs=state['runs']
    panels=[]
    for i,row in enumerate(runs):
        checkpoint=(Path(state['settings']['baseline_checkpoint']).parent if i==0 else
                    Path(row['directory'])/'stages'/f"joint-{state['settings']['steps']:05d}")
        panels.append(torch.load(checkpoint/'intermediates.pt',weights_only=True))
    names=['Source','Baseline','A: cycle 0.1','B: + tokens','C: + foreground']
    learned=[data['image']]+[p['field_to_image'] for p in panels]
    physical=[data['image']]+[render_field(p['multiview_to_field'],side=state['settings']['config']['image_side']) for p in panels]
    for images,filename,title in [(learned,'final-images.png','Learned final image reconstruction'),
                                   (physical,'physical-fields.png','Physically rendered predicted fields')]:
        fig,axes=plt.subplots(len(data['text']),5,figsize=(13,2.5*len(data['text'])),squeeze=False)
        for i,spec in enumerate(data['specs']):
            for ax,panel,label in zip(axes[i],images,names):
                ax.imshow(panel[i].cpu().clamp(0,1),origin='lower')
                ax.set_title(spec['name']+' · '+label,fontsize=9);ax.axis('off')
        fig.suptitle(title);fig.tight_layout();fig.savefig(output/filename,dpi=130);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=Path('output/radiance-cycle-six-objects-joint'))
    parser.add_argument('--output',type=Path,default=Path('output/radiance-cycle-ablation'))
    parser.add_argument('--notes',type=Path,default=Path('graveyard/radiance-cycle-six-objects/observations.md'))
    parser.add_argument('--steps',type=int)
    parser.add_argument('--lr',type=float)
    args=parser.parse_args()
    torch.set_num_threads(4)
    # Read actual optimizer settings from the user's latest completed checkpoint.
    previous=json.loads((args.baseline/'stages/history.json').read_text())[-1]
    source=args.baseline/'stages'/f"joint-{previous['step']:05d}"/'training.pt'
    saved=torch.load(source,weights_only=True)
    config=Config(**saved['config']);steps=args.steps or previous['step']
    lr=args.lr if args.lr is not None else saved['optimizer']['param_groups'][0]['lr']
    data=torch.load(args.baseline/'dataset.pt',weights_only=True)
    direct=torch.load(args.baseline/'direct.pt',weights_only=True)['field']
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'.gitignore').write_text('*.pt\nstages/\n*/stages/\n*.zip\n')
    baseline=Cycle(config).eval();baseline.load_state_dict(saved['state'])
    baseline_metrics=measure(baseline,data,direct)
    state=dict(settings=dict(steps=steps,lr=lr,seed=731566,config=asdict(config),
                            threads=4,device='cpu',baseline_checkpoint=str(source)),runs=[])
    state['runs'].append(dict(label='Baseline',status='complete',directory=str(args.baseline),config=asdict(config),
                              parameters=sum(p.numel() for p in baseline.parameters()),cycle_weight=1.,
                              foreground_balanced=False,metrics=baseline_metrics,
                              observation='Re-evaluated the saved user checkpoint with the same metric definitions as the new runs. Baseline training time was not recorded.'))
    del baseline,saved
    large=Config(**dict(asdict(config),tokens=64,width=64,heads=4,blocks=2))
    experiments=[('A · cycle weight 0.1','a-cycle-weight',config,False),
                 ('B · add 64×64 token features','b-token-capacity',large,False),
                 ('C · add foreground-balanced images','c-foreground-images',large,True)]
    for label,name,model_config,foreground in experiments:
        state['runs'].append(dict(label=label,status='pending',directory=str(args.output/name),config=asdict(model_config),
                                  cycle_weight=.1,foreground_balanced=foreground))
    def persist():
        (args.output/'results.json').write_text(json.dumps(state,indent=2))
        write_notes(args.notes,state)
    persist()
    for row in state['runs'][1:]:
        directory=Path(row['directory']);directory.mkdir(exist_ok=True)
        row['status']='running';row['started_at']=datetime.now(timezone.utc).isoformat();persist()
        print('START',row['label'],flush=True)
        started=time.monotonic()
        try:
            model,history=train_cycle(data,Config(**row['config']),directory/'stages',steps=steps,lr=lr,seed=731566,
                                      report_every=500,checkpoint_every=steps,cycle_weight=.1,
                                      foreground_balanced=row['foreground_balanced'])
            row['minutes']=(time.monotonic()-started)/60
            row['parameters']=sum(p.numel() for p in model.parameters())
            row['metrics']=measure(model,data,direct)
            row['status']='complete';row['completed_at']=datetime.now(timezone.utc).isoformat()
            (directory/'metrics.json').write_text(json.dumps(row['metrics'],indent=2))
            (directory/'run.json').write_text(json.dumps({k:v for k,v in row.items() if k!='metrics'},indent=2))
            print('COMPLETE',row['label'],averages(row['metrics']),flush=True)
            del model
            persist()
        except BaseException as error:
            row['status']='failed';row['error']=repr(error);persist();raise
    render_comparison(state,data,args.output)
    persist()
    print('ALL THREE COMPLETE:',args.notes,flush=True)


if __name__=='__main__':
    main()
