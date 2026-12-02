"""Reproduce the original six-object staged recipe from fresh weights."""
from pathlib import Path
from dataclasses import asdict
from datetime import datetime,timezone
import json,shutil,time
import torch
from .core import Config,Cycle
from .experiment import train_cycle
from .ablate import measure,averages
from .pretrain_experiment import independent_metrics
from .contrast_experiment import comparison_figure


def main():
    root=next(parent for parent in Path(__file__).resolve().parents if (parent/'notebooks').is_dir() and (parent/'assets').is_dir())
    source=root/'output/radiance-cycle-six-objects'
    output=root/'output/radiance-cycle-restored'
    if (output/'run.json').exists():
        raise FileExistsError(f'Preserve completed runs: choose a fresh output folder before rerunning {output}')
    output.mkdir(exist_ok=True)
    (output/'.gitignore').write_text('*.pt\nstages/\n*.zip\n')
    torch.set_num_threads(4)
    config=Config(image_side=64,field_side=32,tokens=8,width=32,blocks=2)
    data=torch.load(source/'dataset.pt',weights_only=True)
    direct=torch.load(source/'direct.pt',weights_only=True)['field']
    # Identical targets isolate the training recipe from asset/data processing.
    recent_data=torch.load(root/'output/radiance-cycle-pretrained/dataset.pt',weights_only=True)
    for key in ['text','image','multiview','field']:
        torch.testing.assert_close(data[key],recent_data[key],atol=0,rtol=0)
    for name in ['dataset.pt','direct.pt']:
        destination=output/name
        if not destination.exists():
            shutil.copy2(source/name,destination)
    settings=dict(config=asdict(config),steps=2000,pretrain_steps=600,lr=.002,joint_lr=.0002,
        reset_joint_optimizer=True,joint_teacher_weight=.5,cycle_weight=1.,foreground_balanced=False,
        contrastive_weight=0.,seed=731566,training_mode='pretrain_then_joint',
        started_at=datetime.now(timezone.utc).isoformat())
    (output/'run.json').write_text(json.dumps(settings,indent=2))
    started=time.monotonic()
    model,history=train_cycle(data,config,output/'stages',steps=2000,pretrain_steps=600,lr=.002,
        joint_lr=.0002,reset_joint_optimizer=True,joint_teacher_weight=.5,
        report_every=200,checkpoint_every=2000,seed=731566,save_initial_checkpoint=False)
    settings.update(minutes=(time.monotonic()-started)/60,completed_at=datetime.now(timezone.utc).isoformat())
    def load(path):
        saved=torch.load(path,weights_only=True)
        m=Cycle(Config(**saved['config'])).eval();m.load_state_dict(saved['state']);return m
    original=load(source/'stages/joint-01400/training.pt')
    recent=load(root/'output/radiance-cycle-pretrained/stages/joint-08000/training.pt')
    metrics=measure(model,data,direct)
    independent,_=independent_metrics(model,data)
    result=dict(settings=settings,metrics=metrics,independent_metrics=independent,
        original_metrics=measure(original,data,direct),recent_metrics=measure(recent,data,direct),
        max_original_weight_difference=max(float((value-original.state_dict()[key]).abs().max())
            for key,value in model.state_dict().items()))
    for name,value in [('run',settings),('metrics',metrics),('results',result)]:
        (output/f'{name}.json').write_text(json.dumps(value,indent=2))
    comparison_figure(data,recent,model,output/'comparison.png',labels=('E: recent settings','F: restored recipe'))
    comparison_figure(data,original,model,output/'reproduction.png',labels=('Original recipe','F: reproduced'))
    notes=root/'graveyard/radiance-cycle-six-objects/observations.md'
    s=notes.read_text().split('\n## F — restore the original six-object recipe\n')[0]
    s+='\n## F — restore the original six-object recipe\n\nRestore the full original recipe from fresh initialization: 8 tokens × 32 features (1,952,760 parameters), 600 independent steps at **0.002**, then restart Adam for 1,400 joint steps at **0.0002**. Joint training adds **0.5 × clean teacher-input losses** to the connected-chain losses. Cycle weight 1; foreground balancing and contrastive matching disabled. Same six objects, bit-identical cached targets, 64×64 images, 32³ field, seed 731566. The coordinate diagnostic is reused; it does not initialize the cycle.\n\n'
    s+='| Run | First image PSNR | Last image PSNR | Foreground image PSNR | Physical novel-camera PSNR | Embedding cosine |\n|---|---:|---:|---:|---:|---:|\n'
    for label,key in [('Original six-object staged run','original_metrics'),('E: recent 4,000 + 4,000 at 2e-5','recent_metrics'),('F: restored original recipe','metrics')]:
        a=averages(result[key]);s+=f"| {label} | {a['first_image_psnr']:.2f} | {a['last_image_psnr']:.2f} | {a['last_image_fg_psnr']:.2f} | {a['cycle_novel_camera_psnr']:.2f} | {a['embedding_cosine']:.4f} |\n"
    s+='\n| Object | Final image PSNR E → F | Physical novel-camera PSNR E → F |\n|---|---:|---:|\n'
    for name,m in metrics.items():
        prev=result['recent_metrics'][name];s+=f"| {name} | {prev['last_image_psnr']:.2f} → {m['last_image_psnr']:.2f} | {prev['cycle_novel_camera_psnr']:.2f} → {m['cycle_novel_camera_psnr']:.2f} |\n"
    s+=f"\nMaximum absolute weight difference versus the original saved six-object model: **{result['max_original_weight_difference']:.8g}**. This restores several settings together and cannot attribute the difference specifically to LR, architecture, optimizer reset, or teacher-input regularization. The original three-object result (33.73 dB) has fewer objects and remains a separate comparison.\n"
    s+='\nStandalone clean-field→image mean PSNR: '+format(sum(m['last_image_psnr'] for m in independent.values())/len(independent),'.2f')+' dB; clean-image→embedding cosine: '+format(sum(m['embedding_cosine'] for m in independent.values())/len(independent),'.4f')+'.\n'
    s+='\n![Recent versus restored recipe](../output/radiance-cycle-restored/comparison.png)\n\n![Original versus reproduction](../output/radiance-cycle-restored/reproduction.png)\n\n[Raw results](../output/radiance-cycle-restored/results.json)\n\nReproduce with `PYTHONPATH=graveyard/radiance-cycle-six-objects MPLBACKEND=Agg .venv/bin/python -m radiance_cycle.restore_experiment` using a fresh output folder. Standalone clean-input and connected-chain measurements remain distinct. Spatial/Fourier encoding remains deferred.\n'
    s=s.replace('**Reminder:** stage pretraining followed by joint fine-tuning remains an open follow-up requested by the user. It has not been ruled out.','**Follow-up completed:** see E and F below.').replace('**Also still open:** pretrain each stage, then jointly fine-tune the assembled chain. The user asked to revisit this after the contrastive result.','**Follow-up completed:** E tests pretraining with recent settings; F restores the original full recipe.')
    notes.write_text(s)
    print('RESTORED',averages(metrics),flush=True)
    print('Original weight difference',result['max_original_weight_difference'],flush=True)


if __name__=='__main__':
    main()
