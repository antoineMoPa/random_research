"""Matched staged fitting with direct physical cube-view supervision."""
from pathlib import Path
from dataclasses import asdict
from datetime import datetime,timezone
import json,shutil,time
import torch
from .core import Config,Cycle,FACES,BACKGROUND,render_field,six_views
from .experiment import train_cycle,psnr
from .ablate import measure,averages
from .pretrain_experiment import independent_metrics
from .contrast_experiment import comparison_figure


@torch.no_grad()
def cube_metrics(model,data):
    field=model(data['text'])['multiview_to_field']
    rendered=six_views(field,data['image'].shape[1])
    rows={}
    for i,spec in enumerate(data['specs']):
        foreground=(data['multiview'][i]-data['multiview'].new_tensor(BACKGROUND)).abs().amax(-1)>1e-5
        empty=data['field'][i,...,3]==0
        rows[spec['name']]=dict(cube_psnr=psnr(rendered[i],data['multiview'][i]),
            cube_fg_psnr=psnr(rendered[i][foreground],data['multiview'][i][foreground]),
            empty_space_opacity=float(field[i,...,3][empty].mean()))
    return rows


@torch.no_grad()
def clean_multiview_metrics(model,data):
    field=model.stages['multiview_to_field'](data['multiview'])
    images=torch.stack([render_field(field,yaw,pitch,data['image'].shape[1])
        for yaw,pitch in ((31,17),(211,-23),(77,52))],dim=1)
    return {spec['name']:dict(novel_camera_psnr=psnr(images[i],data['heldout'][i]))
            for i,spec in enumerate(data['specs'])}


@torch.no_grad()
def van_views(data,baseline,model,path):
    import matplotlib.pyplot as plt
    old=six_views(baseline(data['text'][:1])['multiview_to_field'],64)[0]
    new=six_views(model(data['text'][:1])['multiview_to_field'],64)[0]
    teacher=six_views(data['field'][:1],64)[0]
    fig,axes=plt.subplots(4,6,figsize=(12,8),squeeze=False)
    for row,(grid,label) in enumerate([(data['multiview'][0],'Mesh target'),(teacher,'Voxel target rendered'),(old,'F: physical field'),(new,'G: physical field')]):
        for i,(face,_,_) in enumerate(FACES):
            y,x=divmod(i,3)
            axes[row,i].imshow(grid[y*64:(y+1)*64,x*64:(x+1)*64].cpu().clamp(0,1),origin='lower')
            axes[row,i].set_title(label+'\n'+face,fontsize=9);axes[row,i].axis('off')
    fig.tight_layout();fig.savefig(path,dpi=140);plt.close(fig)


def write_report(root,result,output):
    p=root/'graveyard/radiance-cycle-six-objects/observations.md'
    text=p.read_text().split('\n## G — physical render supervision\n')[0]
    text+='\n## G — physical render supervision\n\nRetain F\'s original recipe and add one physical-render objective: **weight 1.0**, foreground/background balanced within each object. Render the predicted field through the differentiable trilinear volume renderer and compare to the exact matching mesh cube-face target. Use full **64×64** targets and **64 ray samples**. One camera per update, cycling deterministically through `-X, +X, -Y, +Y, -Z, +Z`; this covers all six without storing six render graphs per update. The independent phase covers each camera 100 times; the 1,400 joint updates cover each 233 or 234 times.\n\n'
    text+='Voxel supervision remains unchanged. The render term is active during independent field-stage pretraining, through the connected predicted chain during joint training, and in the existing 0.5-weight auxiliary teacher-input pass. Existing reconstruction and cycle losses retain their F settings. No new capacity, spatial encoding, dataset change, or extra updates. All models start from the same fresh seed, with 600 steps at .002 then an Adam restart for 1,400 steps at .0002. The three novel evaluation cameras never enter training.\n\n'
    text+='| Mean metric | F: original recipe | G: add physical loss | Change |\n|---|---:|---:|---:|\n'
    before=averages(result['baseline_metrics']);after=averages(result['metrics'])
    for key in ['first_image_psnr','last_image_psnr','last_image_fg_psnr','cycle_novel_camera_psnr','cycle_foreground_psnr','embedding_cosine']:
        text+=f"| {key} | {before[key]:.4f} | {after[key]:.4f} | {after[key]-before[key]:+.4f} |\n"
    text+='\n| Object | Novel physical PSNR F → G | Novel physical foreground PSNR F → G | Six-face physical PSNR F → G | Mean empty-space opacity F → G |\n|---|---:|---:|---:|---:|\n'
    for name,m in result['metrics'].items():
        old=result['baseline_metrics'][name];a=result['baseline_cube_metrics'][name];b=result['cube_metrics'][name]
        text+=f"| {name} | {old['cycle_novel_camera_psnr']:.2f} → {m['cycle_novel_camera_psnr']:.2f} | {old['cycle_foreground_psnr']:.2f} → {m['cycle_foreground_psnr']:.2f} | {a['cube_psnr']:.2f} → {b['cube_psnr']:.2f} | {a['empty_space_opacity']:.4f} → {b['empty_space_opacity']:.4f} |\n"
    if result.get('observation'):text+='\n'+result['observation']+'\n'
    if result.get('clean_multiview_metrics'):
        clean=result['clean_multiview_metrics']['Car']['novel_camera_psnr']
        chain=result['metrics']['Car']['cycle_novel_camera_psnr']
        text+=f'\n**Clean-input diagnostic:** feeding exact mesh six-view images directly to the field stage gives van novel-camera PSNR {clean:.2f} dB, versus {chain:.2f} dB through the full chain. Clean inputs do not repair the van: the field stage itself remains a fitting problem. This does not distinguish architecture limits from optimization limits.\n'
    text+='\nThe cube-face scores measure supervised cameras; the novel-camera scores are the stronger test of view consistency, though the same six objects are fitted. Empty-space opacity is evaluated against target-empty voxels; a lower value alone does not prove correct geometry. Mesh/field representation mismatch remains because targets include lighting and thin surfaces that a view-independent 32³ shell cannot exactly reproduce.\n'
    text+='\nThe van comparison includes the physically rendered target voxels as well as mesh targets and F/G predictions, separating representation error from learned-field error.\n'
    text+='\n![Van: all six physical cube views](../output/radiance-cycle-render-supervised/van-views.png)\n\n![F versus G: learned images and physical fields](../output/radiance-cycle-render-supervised/comparison.png)\n\n[Settings and raw measurements](../output/radiance-cycle-render-supervised/results.json)\n\nReproduce with `PYTHONPATH=graveyard/radiance-cycle-six-objects MPLBACKEND=Agg .venv/bin/python -m radiance_cycle.render_experiment` in a fresh output directory. This is one weight and one seed, and does not isolate foreground balancing from the new render objective. Spatial/Fourier encoding remains deferred.\n'
    p.write_text(text)


def main():
    root=next(parent for parent in Path(__file__).resolve().parents if (parent/'notebooks').is_dir() and (parent/'assets').is_dir());source=root/'output/radiance-cycle-restored';output=root/'output/radiance-cycle-render-supervised'
    if (output/'run.json').exists():raise FileExistsError('Preserve this run; select a fresh output directory before rerunning.')
    output.mkdir(exist_ok=True);(output/'.gitignore').write_text('*.pt\nstages/\n*.zip\n')
    torch.set_num_threads(4)
    config=Config(image_side=64,field_side=32,tokens=8,width=32,blocks=2)
    data=torch.load(source/'dataset.pt',weights_only=True);direct=torch.load(source/'direct.pt',weights_only=True)['field']
    for name in ['dataset.pt','direct.pt']:shutil.copy2(source/name,output/name)
    saved=torch.load(source/'stages/joint-02000/training.pt',weights_only=True);baseline=Cycle(config).eval();baseline.load_state_dict(saved['state'])
    settings=dict(config=asdict(config),steps=2000,pretrain_steps=600,lr=.002,joint_lr=.0002,reset_joint_optimizer=True,
        joint_teacher_weight=.5,cycle_weight=1.,foreground_balanced=False,contrastive_weight=0.,seed=731566,
        physical_weight=1.,physical_steps=64,physical_foreground_balanced=True,physical_side=64,
        camera_schedule='(global_step - 1) % 6',training_mode='pretrain_then_joint',started_at=datetime.now(timezone.utc).isoformat())
    (output/'run.json').write_text(json.dumps(settings,indent=2));started=time.monotonic()
    model,history=train_cycle(data,config,output/'stages',steps=2000,pretrain_steps=600,lr=.002,joint_lr=.0002,
        reset_joint_optimizer=True,joint_teacher_weight=.5,physical_weight=1.,physical_steps=64,
        physical_foreground_balanced=True,report_every=100,checkpoint_every=2000,seed=731566,save_initial_checkpoint=False)
    settings.update(minutes=(time.monotonic()-started)/60,completed_at=datetime.now(timezone.utc).isoformat())
    independent,_=independent_metrics(model,data)
    result=dict(settings=settings,metrics=measure(model,data,direct),baseline_metrics=measure(baseline,data,direct),
        independent_metrics=independent,cube_metrics=cube_metrics(model,data),baseline_cube_metrics=cube_metrics(baseline,data),
        clean_multiview_metrics=clean_multiview_metrics(model,data),
        baseline_clean_multiview_metrics=clean_multiview_metrics(baseline,data))
    for name,value in [('run',settings),('metrics',result['metrics']),('results',result)]:
        (output/f'{name}.json').write_text(json.dumps(value,indent=2))
    comparison_figure(data,baseline,model,output/'comparison.png',labels=('F: original recipe','G: physical supervision'))
    van_views(data,baseline,model,output/'van-views.png');write_report(root,result,output)
    print('COMPLETE G',averages(result['metrics']),flush=True)
    print('BASELINE F',averages(result['baseline_metrics']),flush=True)


if __name__=='__main__':main()
