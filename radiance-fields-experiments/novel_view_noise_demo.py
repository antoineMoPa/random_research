"""Create paired visuals of background robustness using the same held-out source."""
import argparse
from pathlib import Path
import torch
from PIL import Image
from novel_view import OUT, CACHE, BASELINE, ViewGenerator, pipeline, update
from novel_view_fusion import generate, evaluation_examples
from rolling_orbit import variants, source_image, fresh_examples
from opacity_calibration import held_out_examples
from novel_view_visual_report import publish_latest


def load(path,device):
    saved=torch.load(path,weights_only=True,map_location='cpu')
    model=ViewGenerator(saved.get('pose_film',False),saved.get('geometric',False),saved.get('composite',False),saved.get('source_pose',False),saved.get('pixel_lift',False))
    model.load_state_dict(saved['state']);return model.to(device).eval()

@torch.inference_mode()
def main(label,checkpoint,device):
    earlier=CACHE/'generators/v3a-parent.pt'
    previous=load(earlier if earlier.exists() else BASELINE/'novel-view/generator.pt',device)
    current=load(checkpoint,device)
    rng=torch.Generator(device=device).manual_seed(20261223)
    for cohort,factory in [('held_out',held_out_examples),('fresh',fresh_examples)]:
        for index,(_,name,target,rgb) in enumerate(evaluation_examples(cohort,factory)):
            if index not in (0,2): continue
            target=target[None].to(device);source=source_image(target,rgb,device)
            reference=pipeline.render_field(target,*pipeline.NOVEL[0],side=64)[0]
            images=variants(source,rng,extended=True)
            rows=[]
            for condition in ('clean','patterned background','white background'):
                x=images[condition];old=generate(previous,x,[pipeline.NOVEL[0]],rgb=True)[0,0,...,:3];new=generate(current,x,[pipeline.NOVEL[0]],rgb=True)[0,0,...,:3]
                rows.append(torch.cat([v.flip(0) for v in (x[0],reference,old,new)],dim=1))
            panel=pipeline.quantize(torch.cat(rows,dim=0)).cpu().numpy()
            Image.fromarray(panel).save(OUT/f'{label}-noise-demo-{cohort}-{name.replace("/","-")[:48]}.webp',lossless=True)
            if index==2:break
    publish_latest(f'novel-view-{label}')
    update(f'{label} visual background comparison','Paired images compare the earlier generator and the new generator under identical clean, patterned, and white-background inputs.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--label',required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--device',default='cuda');a=p.parse_args();torch.set_num_threads(2);main(a.label,a.checkpoint,a.device)
