"""Run the same small experiment as the notebook, with offline cached embeddings."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import torch
from .core import Config, render_field
from .data import build_dataset
from .experiment import train_direct,train_cycle,evaluate
from .reporting import print_metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('radiance-fields-experiments/data/manual/runs'))
    parser.add_argument('--direct-steps',type=int,default=2400)
    parser.add_argument('--teacher-steps',type=int,default=600)
    parser.add_argument('--joint-steps',type=int,default=1400)
    parser.add_argument('--image-side',type=int,default=64)
    parser.add_argument('--field-side',type=int,default=32)
    parser.add_argument('--surface-samples',type=int,default=640_000)
    parser.add_argument('--report-every',type=int,default=250)
    parser.add_argument('--allow-download',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[3]
    torch.manual_seed(731565)
    torch.set_num_threads(4)
    config=Config(image_side=args.image_side,field_side=args.field_side,tokens=8,width=32,blocks=2)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'.gitignore').write_text('*.pt\nstages/\n*.zip\n')
    (args.output/'run.json').write_text(json.dumps(dict(config=asdict(config),
        direct_steps=args.direct_steps,teacher_steps=args.teacher_steps,joint_steps=args.joint_steps,
        surface_samples=args.surface_samples,report_every=args.report_every),indent=2))
    data=build_dataset(root,config,samples=args.surface_samples,offline=not args.allow_download)
    torch.save(dict(version=1,config=asdict(config),**data),args.output/'dataset.pt')
    direct,fields,history=train_direct(data,config,steps=args.direct_steps,batch=192)
    torch.save(dict(version=1,config=asdict(config),state=direct.state_dict(),field=fields.cpu(),history=history),args.output/'direct.pt')
    model,_=train_cycle(data,config,args.output/'stages',teacher_steps=args.teacher_steps,joint_steps=args.joint_steps,report_every=args.report_every)
    report=evaluate(model,data,fields)
    (args.output/'metrics.json').write_text(json.dumps(report,indent=2))
    print_metrics(report)
    # Representation / direct baseline visual comparison, independent of the cycle.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with torch.no_grad():
        teacher=render_field(data['field'],side=config.image_side)
        fitted=render_field(fields,side=config.image_side)
    fig,axes=plt.subplots(3,3,figsize=(8,8))
    for i in range(3):
        for j,(panel,title) in enumerate(zip((data['image'],teacher,fitted),('Mesh','Radiance teacher','Direct neural field'))):
            axes[i,j].imshow(panel[i].cpu().clamp(0,1),origin='lower')
            axes[i,j].set_title(data['specs'][i]['name']+' · '+title,fontsize=9);axes[i,j].axis('off')
    fig.tight_layout();fig.savefig(args.output/'direct-comparison.png',dpi=140);plt.close(fig)

if __name__=='__main__':
    main()
