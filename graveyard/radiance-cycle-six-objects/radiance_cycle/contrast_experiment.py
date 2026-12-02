"""Compare sampled object matching against foreground-balanced run C."""
import json
from pathlib import Path
from datetime import datetime,timezone
import time
import torch
from .core import Cycle,Config,render_field
from .contrastive import MATCHING_STAGES,object_features
from .experiment import train_cycle
from .ablate import measure,averages


@torch.no_grad()
def feature_matches(model,data):
    outputs=model(data['text'])
    result={}
    for stage,target,kind in MATCHING_STAGES:
        predicted=object_features(outputs[stage],kind)
        actual=object_features(data[target],kind)
        distance=(predicted[:,None]-actual[None,:]).square().mean(-1)
        nearest=distance.argmin(1)
        result[stage]=dict(correct=int((nearest==torch.arange(len(nearest))).sum()),
                           nearest=[data['specs'][int(i)]['name'] for i in nearest],
                           distances=distance.tolist())
    return result


@torch.no_grad()
def comparison_figure(data,baseline,new,path,labels=('C','D')):
    import matplotlib.pyplot as plt
    old=baseline(data['text']);current=new(data['text'])
    side=data['image'].shape[1]
    panels=[data['image'],old['field_to_image'],current['field_to_image'],
            render_field(old['multiview_to_field'],side=side),render_field(current['multiview_to_field'],side=side)]
    names=['Source',labels[0]+'\nFinal image',labels[1]+'\nFinal image',labels[0]+'\nPhysical field',labels[1]+'\nPhysical field']
    fig,axes=plt.subplots(len(data['text']),5,figsize=(13,2.5*len(data['text'])),squeeze=False)
    for row,spec in enumerate(data['specs']):
        for ax,panel,label in zip(axes[row],panels,names):
            ax.imshow(panel[row].cpu().clamp(0,1),origin='lower');ax.set_title(spec['name']+'\n'+label,fontsize=9);ax.axis('off')
    fig.tight_layout();fig.savefig(path,dpi=130);plt.close(fig)



def write_observations(root,result,output):
    notes=Path(root)/'graveyard/radiance-cycle-six-objects/observations.md'
    text=notes.read_text()
    marker='\n## D — sampled object-contrastive matching\n'
    future='\n## Future toolbag: spatial positional encoding\n'
    before,tail=text.split(marker,1) if marker in text else (text,'')
    future_text=future+tail.split(future,1)[1] if future in tail else ''
    old,new=result['baseline_metrics'],result['metrics']
    a,b=averages(old),averages(new)
    section=marker+f"\nCompleted: {result['settings']['steps']:,} full-chain updates at learning rate {result['settings']['lr']:g}, fresh initialization, same seed/configuration/targets as C.\n\n"
    section+='This adds one objective to C: match each predicted representation to its own target against three sampled targets from distinct other asset IDs in the current batch. Repeated views of the same asset cannot become negatives. There are 24 candidate scores per stage per six-object update; no full-dataset pair matrix is constructed.\n\n'
    section+='Fixed differentiable features pool background-relative RGB and foreground-energy maps for images, and premultiplied RGB plus opacity for fields. A learned identity classifier is not used. The four stage matching losses are averaged, weighted by **0.01**, and added to existing full-resolution reconstruction losses; temperature is **0.01**. All five transitions remain jointly trained from step 1.\n\n'
    section+='| Mean metric | C | D: sampled matching | Change |\n|---|---:|---:|---:|\n'
    labels=[('last_image_psnr','Final image PSNR'),('last_image_fg_psnr','Foreground image PSNR'),
            ('cycle_novel_camera_psnr','Physical novel-camera PSNR'),('cycle_foreground_psnr','Physical foreground PSNR'),
            ('embedding_cosine','Embedding cosine')]
    for key,label in labels:section+=f"| {label} | {a[key]:.4f} | {b[key]:.4f} | {b[key]-a[key]:+.4f} |\n"
    section+='\n| Object | Final image PSNR C → D | Foreground image PSNR C → D | Physical field PSNR C → D | Embedding cosine D |\n|---|---:|---:|---:|---:|\n'
    for name,m in new.items():
        c=old[name]
        section+=f"| {name} | {c['last_image_psnr']:.2f} → {m['last_image_psnr']:.2f} | {c['last_image_fg_psnr']:.2f} → {m['last_image_fg_psnr']:.2f} | {c['cycle_novel_camera_psnr']:.2f} → {m['cycle_novel_camera_psnr']:.2f} | {m['embedding_cosine']:.4f} |\n"
    section+='\nFixed-feature nearest-target matching is a diagnostic distinct from embedding retrieval:\n\n| Representation | C correct | D correct |\n|---|---:|---:|\n'
    for stage,row in result['feature_matches'].items():
        section+=f"| {stage} | {result['baseline_feature_matches'][stage]['correct']}/6 | {row['correct']}/6 |\n"
    if result.get('observation'):section+='\n'+result['observation']+'\n'
    relative=Path(output).relative_to(root)
    section+=f'\n![C versus D image and physical-field comparison](../{relative}/comparison.png)\n\n[Raw metrics](../{relative}/metrics.json) · [Run settings and matching diagnostics](../{relative}/results.json)\n'
    section+='\nThis is one seed and one matching weight, temperature, feature map, and negative count. It does not establish whether every contrastive design helps. Different assets with identical conditioning would require additional input information or a generative latent; contrastive loss cannot resolve that ambiguity by itself.\n'
    section+='\n**Reminder:** stage pretraining followed by joint fine-tuning remains an open follow-up requested by the user. It has not been ruled out.\n'
    notes.write_text(before+section+future_text)


def main():
    torch.set_num_threads(4)
    root=next(parent for parent in Path(__file__).resolve().parents if (parent/'notebooks').is_dir() and (parent/'assets').is_dir())
    source=root/'output/radiance-cycle-ablation/c-foreground-images'
    output=root/'output/radiance-cycle-object-contrastive';output.mkdir(exist_ok=True)
    (output/'.gitignore').write_text('*.pt\nstages/\n*.zip\n')
    previous=json.loads((source/'run.json').read_text())
    saved=torch.load(source/'stages/joint-08000/training.pt',weights_only=True)
    config=Config(**saved['config']);lr=saved['optimizer']['param_groups'][0]['lr']
    data=torch.load(root/'output/radiance-cycle-six-objects-joint/dataset.pt',weights_only=True)
    direct=torch.load(root/'output/radiance-cycle-six-objects-joint/direct.pt',weights_only=True)['field']
    baseline=Cycle(config).eval();baseline.load_state_dict(saved['state'])
    metadata=dict(config=saved['config'],steps=8000,lr=lr,seed=731566,cycle_weight=.1,foreground_balanced=True,
                  contrastive_weight=.01,contrastive_negatives=3,contrastive_temperature=.01,
                  matching_stages=[s for s,_,_ in MATCHING_STAGES],
                  sampling='in_batch_distinct_asset_ids',feature_encoder='fixed_spatial_pooling_rgb_energy_and_field_emission',
                  started_at=datetime.now(timezone.utc).isoformat())
    (output/'run.json').write_text(json.dumps(metadata,indent=2))
    baseline_metrics=measure(baseline,data,direct)
    baseline_matches=feature_matches(baseline,data)
    print('START D: 8000 joint steps, three sampled negatives, matching weight 0.01, temperature 0.01',flush=True)
    start=time.monotonic()
    model,history=train_cycle(data,config,output/'stages',steps=metadata['steps'],lr=metadata['lr'],
                seed=metadata['seed'],report_every=500,checkpoint_every=metadata['steps'],
                cycle_weight=metadata['cycle_weight'],foreground_balanced=metadata['foreground_balanced'],
                contrastive_weight=metadata['contrastive_weight'],contrastive_negatives=metadata['contrastive_negatives'],
                contrastive_temperature=metadata['contrastive_temperature'])
    metadata['minutes']=(time.monotonic()-start)/60;metadata['completed_at']=datetime.now(timezone.utc).isoformat()
    metrics=measure(model,data,direct)
    matches=feature_matches(model,data)
    result=dict(settings=metadata,baseline_metrics=baseline_metrics,metrics=metrics,
                baseline_feature_matches=baseline_matches,feature_matches=matches)
    (output/'run.json').write_text(json.dumps(metadata,indent=2))
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2))
    (output/'results.json').write_text(json.dumps(result,indent=2))
    comparison_figure(data,baseline,model,output/'comparison.png')
    write_observations(root,result,output)
    print('COMPLETE D',averages(metrics),flush=True)
    print('Previous C',averages(baseline_metrics),flush=True)
    print('Feature matching', {name:row['correct'] for name,row in matches.items()},flush=True)


if __name__=='__main__':
    main()
