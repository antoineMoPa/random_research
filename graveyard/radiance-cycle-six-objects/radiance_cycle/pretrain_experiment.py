"""Matched independent pretraining + joint fine-tuning, including assembly diagnostics."""
from pathlib import Path
from datetime import datetime,timezone
import json,time
import torch
from torch.nn import functional as F
from .core import Cycle,Config,STAGES
from .experiment import train_cycle,cycle_losses,field_loss,psnr
from .ablate import measure,averages
from .contrast_experiment import feature_matches,comparison_figure


@torch.no_grad()
def independent_metrics(model,data):
    _,outputs=cycle_losses(model,data,True,teacher_inputs=True)
    result={}
    for i,spec in enumerate(data['specs']):
        result[spec['name']]=dict(first_image_psnr=psnr(outputs['text_to_image'][i],data['image'][i]),
            six_view_psnr=psnr(outputs['image_to_multiview'][i],data['multiview'][i]),
            field_loss=float(field_loss(outputs['multiview_to_field'][i],data['field'][i])),
            last_image_psnr=psnr(outputs['field_to_image'][i],data['image'][i]),
            embedding_cosine=float(F.cosine_similarity(outputs['image_to_text'][i:i+1],data['text'][i:i+1])))
    return result,outputs


@torch.no_grad()
def boundary_figure(data,independent,assembled,final,cold,path):
    import matplotlib.pyplot as plt
    panels=[data['image'],independent['field_to_image'],assembled(data['text'])['field_to_image'],
            final(data['text'])['field_to_image'],cold(data['text'])['field_to_image']]
    labels=['Source','Pretrained stage\n(clean field)','Assembled chain\n(no joint updates)','After joint\nfine-tuning','D: joint\nfrom scratch']
    fig,axes=plt.subplots(len(data['text']),5,figsize=(13,2.5*len(data['text'])),squeeze=False)
    for i,spec in enumerate(data['specs']):
        for ax,panel,label in zip(axes[i],panels,labels):
            ax.imshow(panel[i].cpu().clamp(0,1),origin='lower');ax.set_title(spec['name']+'\n'+label,fontsize=8);ax.axis('off')
    fig.tight_layout();fig.savefig(path,dpi=130);plt.close(fig)


def write_report(root,result,output):
    notes=root/'graveyard/radiance-cycle-six-objects/observations.md'
    text=notes.read_text();marker='\n## E — stage pretraining followed by joint fine-tuning\n'
    text=text.split(marker,1)[0]
    s=result['settings']
    text+=marker+f"\nCompleted {s['pretrain_steps']:,} independent teacher-input updates, then {s['steps']-s['pretrain_steps']:,} full-chain joint updates. Total **{s['steps']:,}**; learning rate **{s['lr']:g}**, same architecture, targets, seed, reconstruction, foreground, and contrastive settings as D. Weights and Adam state are retained across the switch.\n\n"
    text+='During pretraining each stage sees its true input and learns its own target; matching losses remain per-object, while the cross-stage image-cycle term is disabled so the stage fits are independent. During fine-tuning all five stages consume predictions and train jointly, with the image-cycle term restored. This is a schedule change, not a larger update budget.\n\n'
    text+='The phase-boundary model is evaluated in two ways: independently on clean teacher inputs, and as the assembled chain **before any joint update**. This distinguishes input-distribution mismatch from damage caused by subsequent fine-tuning.\n\n'
    text+='| Measurement | Last image PSNR | Foreground image PSNR | Physical novel-camera PSNR | Embedding cosine | Retrieval |\n|---|---:|---:|---:|---:|---:|\n'
    for label,key in [('D: 8,000 joint from scratch','baseline_metrics'),('E: assembled after pretraining, no joint updates','assembled_metrics'),('E: after joint fine-tuning','metrics')]:
        m=result[key];a=averages(m)
        text+=f"| {label} | {a['last_image_psnr']:.2f} | {a['last_image_fg_psnr']:.2f} | {a['cycle_novel_camera_psnr']:.2f} | {a['embedding_cosine']:.4f} | {sum(r['retrieval_correct'] for r in m.values())}/6 |\n"
    text+='\nIndependent stage fits at the pretraining boundary (teacher inputs):\n\n| Object | Text→image PSNR | Image→six views PSNR | Field→image PSNR | Image→embedding cosine |\n|---|---:|---:|---:|---:|\n'
    for name,m in result['independent_metrics'].items():
        text+=f"| {name} | {m['first_image_psnr']:.2f} | {m['six_view_psnr']:.2f} | {m['last_image_psnr']:.2f} | {m['embedding_cosine']:.4f} |\n"
    if result.get('observation'):text+='\n'+result['observation']+'\n'
    relative=output.relative_to(root)
    text+=f'\n![Stage fits and assembly transition](../{relative}/transition.png)\n\n![Joint-only versus pretrained pipeline](../{relative}/comparison.png)\n\n[Raw phase measurements](../{relative}/results.json)\n'
    text+='\nThis is one matched schedule at one seed. The spatial/Fourier encoding idea remains a separate future experiment; it was not added here.\n'
    notes.write_text(text)


def main():
    torch.set_num_threads(4)
    root=next(parent for parent in Path(__file__).resolve().parents if (parent/'notebooks').is_dir() and (parent/'assets').is_dir())
    source=root/'output/radiance-cycle-object-contrastive'
    output=root/'output/radiance-cycle-pretrained';output.mkdir(exist_ok=True)
    (output/'.gitignore').write_text('*.pt\nstages/\n*.zip\n')
    saved=torch.load(source/'stages/joint-08000/training.pt',weights_only=True)
    config=Config(**saved['config'])
    data=torch.load(root/'output/radiance-cycle-six-objects-joint/dataset.pt',weights_only=True)
    direct=torch.load(root/'output/radiance-cycle-six-objects-joint/direct.pt',weights_only=True)['field']
    baseline=Cycle(config).eval();baseline.load_state_dict(saved['state'])
    settings=dict(config=saved['config'],steps=8000,pretrain_steps=4000,lr=2e-5,seed=731566,
                  cycle_weight=.1,foreground_balanced=True,contrastive_weight=.01,
                  contrastive_negatives=3,contrastive_temperature=.01,
                  training_mode='pretrain_then_joint',started_at=datetime.now(timezone.utc).isoformat())
    (output/'run.json').write_text(json.dumps(settings,indent=2))
    print('START E: 4000 independent pretraining + 4000 joint fine-tuning; same model/targets/lr/total updates as D',flush=True)
    started=time.monotonic()
    model,history=train_cycle(data,config,output/'stages',steps=settings['steps'],pretrain_steps=settings['pretrain_steps'],
        lr=settings['lr'],seed=settings['seed'],cycle_weight=.1,foreground_balanced=True,
        contrastive_weight=.01,contrastive_negatives=3,contrastive_temperature=.01,
        report_every=500,checkpoint_every=8000)
    settings['minutes']=(time.monotonic()-started)/60;settings['completed_at']=datetime.now(timezone.utc).isoformat()
    boundary=torch.load(output/'stages/pretrain-04000/training.pt',weights_only=True)
    assembled=Cycle(config).eval();assembled.load_state_dict(boundary['state'])
    independent,teacher_outputs=independent_metrics(assembled,data)
    after_independent,_=independent_metrics(model,data)
    result=dict(settings=settings,independent_after_metrics=after_independent,baseline_metrics=measure(baseline,data,direct),
                independent_metrics=independent,assembled_metrics=measure(assembled,data,direct),
                metrics=measure(model,data,direct),feature_matches=feature_matches(model,data))
    (output/'run.json').write_text(json.dumps(settings,indent=2))
    (output/'metrics.json').write_text(json.dumps(result['metrics'],indent=2))
    (output/'results.json').write_text(json.dumps(result,indent=2))
    torch.save(teacher_outputs,output/'teacher-input-outputs.pt')
    comparison_figure(data,baseline,model,output/'comparison.png',labels=('D: joint only','E: pretrained'))
    boundary_figure(data,teacher_outputs,assembled,model,baseline,output/'transition.png')
    write_report(root,result,output)
    print('Independent clean-field image mean PSNR',sum(m['last_image_psnr'] for m in independent.values())/len(independent),flush=True)
    print('Assembled before any joint update',averages(result['assembled_metrics']),flush=True)
    print('COMPLETE E',averages(result['metrics']),flush=True)
    print('Previous D',averages(result['baseline_metrics']),flush=True)


if __name__=='__main__':
    main()
