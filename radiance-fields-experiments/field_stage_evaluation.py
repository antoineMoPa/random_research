"""Evaluate the frozen field-stage checkpoint before image retraining completes."""
import argparse
from importlib import import_module
import json
from statistics import mean

import torch

from opacity_calibration import DATA, pipeline, held_out_examples
from latent_noise_probe import geometry


@torch.inference_mode()
def main(number):
    torch.set_num_threads(2)
    folder = DATA/str(number)
    checkpoint = folder/'runs/latent/field-stage.pt'
    checksum = pipeline.training.digest(checkpoint)
    saved = torch.load(checkpoint,weights_only=True,mmap=True,map_location='cpu')
    record = saved['record']
    assert record['experiment']==number
    if isinstance(number, str):
        from daytime_image_teacher import build_model
        model = build_model(record['latent_dim'], variant=record['architecture']['variant'])
    else:
        model = import_module(f'{number:06}').build_model(record['latent_dim'])
    model.load_state_dict(saved['state'],assign=True)
    model.eval()
    rows=[]
    for group,name,target,rgb in held_out_examples():
        target=target[None]
        if rgb is None:
            rgb=pipeline.render_field(target,*pipeline.ISO,side=64)[0]
        rgb=rgb[None]
        bg=rgb.new_tensor(pipeline.BACKGROUND)
        pixels=pipeline.quantize(rgb)
        source=torch.where((pixels==pipeline.quantize(bg)).all(-1,keepdim=True),bg,pixels.float()/255)
        field_code=model.encode(target)
        image_code=model.image_code(source)
        row=dict(group=group,name=name,field=geometry(model.decode(field_code),target),
                 image=geometry(model.decode_image(image_code,source),target),
                 latent_error_rms=float((field_code-image_code).square().mean().sqrt()))
        rows.append(row)
        print(group,name,row['field']['iou'],row['image']['iou'],flush=True)
    summary={route:{metric:mean(row[route][metric] for row in rows) for metric in ('iou','precision','recall')}
             for route in ('field','image')}
    summary['latent_error_rms']=mean(row['latent_error_rms'] for row in rows)
    output=dict(experiment=number,parent=record['parent_experiment'],field_stage_sha256=checksum,
                field_steps=record['field_steps'],summary=summary,scenes=rows)
    (folder/'field-stage-evaluation.json').write_text(json.dumps(output,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('number',type=int)
    main(parser.parse_args().number)
