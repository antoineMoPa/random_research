"""Measure latent displacement and decoder compatibility after a field-stage continuation."""
import argparse
from importlib import import_module
import json
from statistics import mean
import gc

import torch
import torch.nn.functional as F

from opacity_calibration import DATA,pipeline,held_out_examples
from latent_noise_probe import geometry


@torch.inference_mode()
def main(number):
    torch.set_num_threads(2)
    folder=DATA/str(number)
    stage=folder/'runs/latent/field-stage.pt'
    saved=torch.load(stage,weights_only=True,mmap=True,map_location='cpu')
    record=saved['record'];parent=record['parent_experiment']
    prior=json.loads((DATA/str(parent)/'provenance.json').read_text())
    parent_checkpoint=DATA/str(parent)/prior['checkpoint']
    assert pipeline.training.digest(parent_checkpoint)==prior['checkpoint_sha256']
    if isinstance(parent, str):
        from daytime_image_teacher import build_model
        old = build_model(prior['latent_dim'], variant=prior['architecture']['variant'])
    else:
        old=import_module(f'{parent:06}').build_model(prior['latent_dim'])
    old_state=torch.load(parent_checkpoint,weights_only=True,mmap=True,map_location='cpu')['state']
    old.load_state_dict(old_state,assign=True);old.eval()
    examples=[]
    for group,name,target,rgb in held_out_examples():
        target=target[None]
        if rgb is None:rgb=pipeline.render_field(target,*pipeline.ISO,side=64)[0]
        rgb=rgb[None];bg=rgb.new_tensor(pipeline.BACKGROUND);pixels=pipeline.quantize(rgb)
        source=torch.where((pixels==pipeline.quantize(bg)).all(-1,keepdim=True),bg,pixels.float()/255)
        code=old.encode(target);image_code=old.image_code(source)
        examples.append((group,name,target,source,code,image_code))
    del old,old_state;gc.collect()
    if isinstance(number, str):
        from daytime_image_teacher import build_model
        new = build_model(record['latent_dim'], variant=record['architecture']['variant'])
    else:
        new=import_module(f'{number:06}').build_model(record['latent_dim'])
    new.load_state_dict(saved['state'],assign=True);new.eval()
    rows=[]
    for group,name,target,source,code,image_code in examples:
        new_code=new.encode(target);new_image=new.image_code(source)
        row=dict(group=group,name=name,
                 field_code_drift_rms=float((new_code-code).square().mean().sqrt()),
                 field_code_cosine=float(F.cosine_similarity(new_code,code).mean()),
                 image_code_drift_rms=float((new_image-image_code).square().mean().sqrt()),
                 parent_code_new_decoder=geometry(new.decode(code),target),
                 new_code_new_decoder=geometry(new.decode(new_code),target),
                 image_code_new_decoder=geometry(new.decode(new_image),target))
        rows.append(row);print(name,row['field_code_drift_rms'],row['parent_code_new_decoder']['iou'],row['new_code_new_decoder']['iou'],flush=True)
    summary={key:mean(row[key] for row in rows) for key in ('field_code_drift_rms','field_code_cosine','image_code_drift_rms')}
    for route in ('parent_code_new_decoder','new_code_new_decoder','image_code_new_decoder'):
        summary[route]={metric:mean(row[route][metric] for row in rows) for metric in ('iou','precision','recall')}
    output=dict(experiment=number,parent=parent,parent_checkpoint_sha256=prior['checkpoint_sha256'],summary=summary,scenes=rows)
    (folder/'field-stage-drift.json').write_text(json.dumps(output,indent=2));print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('number',type=int);main(parser.parse_args().number)
