"""Run the same small experiment as the notebook, with offline cached embeddings."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import torch
from .core import Config, render_field
from .data import build_dataset
from .experiment import train_direct,train_cycle,evaluate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('output/radiance-cycle-six-objects-joint'))
    parser.add_argument('--direct-steps',type=int,default=2400)
    parser.add_argument('--steps',type=int,default=2000)
    parser.add_argument('--pretrain-steps',type=int,default=0,help='Independent teacher-input updates included in --steps')
    parser.add_argument('--learning-rate',type=float,default=0.0002)
    parser.add_argument('--image-side',type=int,default=64)
    parser.add_argument('--field-side',type=int,default=32)
    parser.add_argument('--surface-samples',type=int,default=640_000)
    parser.add_argument('--report-every',type=int,default=250)
    parser.add_argument('--allow-download',action='store_true')
    args=parser.parse_args()
    root=next(parent for parent in Path(__file__).resolve().parents if (parent/'notebooks').is_dir() and (parent/'assets').is_dir())
    torch.manual_seed(731565)
    torch.set_num_threads(4)
    config=Config(image_side=args.image_side,field_side=args.field_side,tokens=8,width=32,blocks=2)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'.gitignore').write_text('*.pt\nstages/\n*.zip\n')
    (args.output/'run.json').write_text(json.dumps(dict(config=asdict(config),
        direct_steps=args.direct_steps,steps=args.steps,training_mode='pretrain_then_joint' if args.pretrain_steps else 'full_chain',
        pretrain_steps=args.pretrain_steps,learning_rate=args.learning_rate,
        surface_samples=args.surface_samples,report_every=args.report_every),indent=2))
    data=build_dataset(root,config,samples=args.surface_samples,offline=not args.allow_download)
    torch.save(dict(version=1,config=asdict(config),**data),args.output/'dataset.pt')
    direct,fields,history=train_direct(data,config,steps=args.direct_steps,batch=64*len(data['text']))
    torch.save(dict(version=1,config=asdict(config),state=direct.state_dict(),field=fields.cpu(),history=history),args.output/'direct.pt')
    model,_=train_cycle(data,config,args.output/'stages',steps=args.steps,pretrain_steps=args.pretrain_steps,lr=args.learning_rate,report_every=args.report_every)
    report=evaluate(model,data,fields)
    (args.output/'metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    # Representation / direct baseline visual comparison, independent of the cycle.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with torch.no_grad():
        teacher=render_field(data['field'],side=config.image_side)
        fitted=render_field(fields,side=config.image_side)
    fig,axes=plt.subplots(len(data['text']),3,figsize=(8,2.7*len(data['text'])),squeeze=False)
    for i in range(len(data['text'])):
        for j,(panel,title) in enumerate(zip((data['image'],teacher,fitted),('Mesh','Radiance teacher','Direct neural field'))):
            axes[i,j].imshow(panel[i].cpu().clamp(0,1),origin='lower')
            axes[i,j].set_title(data['specs'][i]['name']+' · '+title,fontsize=9);axes[i,j].axis('off')
    fig.tight_layout();fig.savefig(args.output/'direct-comparison.png',dpi=140);plt.close(fig)

if __name__=='__main__':
    main()
