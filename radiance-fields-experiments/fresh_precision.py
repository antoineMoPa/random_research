"""Evaluate an accepted-family checkpoint on the independent fresh geometry cohort."""
import argparse
from importlib import import_module
from html import escape
import json
from statistics import mean

import torch

from daytime_fresh import fresh_objects
from image_ensemble_fresh import metrics
from opacity_calibration import DATA, pipeline


def write_report(number, output):
    folder = DATA/str(number)
    record = json.loads((folder/'provenance.json').read_text())
    parent = record['parent_experiment']
    parent_folder = DATA/str(parent)
    previous = None
    if (parent_folder/'fresh-precision.json').exists():
        previous = json.loads((parent_folder/'fresh-precision.json').read_text())
    elif (parent_folder/'image-ensemble-fresh.json').exists():
        old = json.loads((parent_folder/'image-ensemble-fresh.json').read_text())
        previous = dict(audit=old['audit'], summary={'Field':{'baseline':old['summary']['field_baseline']},
                                                   'Image':{'baseline':old['summary']['baseline']}},
                        scenes=[dict(name=row['name'], Field={'baseline':row['field_baseline']},
                                     Image={'baseline':row['baseline']}) for row in old['scenes']])
    if previous:
        assert previous['audit'] == output['audit']
        assert [row['name'] for row in previous['scenes']] == [row['name'] for row in output['scenes']]
    keys = ('iou','precision','recall','silhouette_iou','rgb_mae')
    rows = []
    for route, settings in output['summary'].items():
        if previous:
            rows.append(f'<tr><th>{route} · {parent}</th>'+''.join(f'<td>{previous["summary"][route]["baseline"][key]:.2%}</td>' for key in keys)+'</tr>')
        for setting, scores in settings.items():
            threshold = .5 if setting == 'baseline' else output['thresholds'][route]
            rows.append(f'<tr><th>{route} · {number} · {threshold:g}</th>'+''.join(f'<td>{scores[key]:.2%}</td>' for key in keys)+'</tr>')
    per_scene = []
    for i,row in enumerate(output['scenes']):
        cells = []
        for route in ('Field','Image'):
            value = row[route]['baseline']['iou']
            if previous:
                old = previous['scenes'][i][route]['baseline']['iou']
                cells.append(f'<td>{old:.2%} → {value:.2%}</td>')
            else:
                cells.append(f'<td>{value:.2%}</td>')
        per_scene.append(f'<tr><th>{escape(row["name"])}</th>{"".join(cells)}</tr>')
    page = f'''<!doctype html><meta charset="utf-8"><title>{number} fresh precision</title>
<style>body{{background:#f1f1f1}}main{{max-width:1000px;margin:auto}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:.5rem;border-bottom:1px solid #ccc}}</style>
<main><h1>Experiment {number} · Independent fresh-cohort precision</h1><p><a href="index.html">Experiment report</a> · <a href="fresh-precision.json">Per-scene scores and source audit</a></p>
<p>One previously unused local real mesh and seven independently constructed procedural shapes. Thresholds were calibrated on seen training scenes. Both paths are evaluated on the same 64³ targets, with three novel silhouette views and target-opacity-weighted voxel RGB error.</p>
<table><tr><th>Route · model · threshold</th><th>IoU</th><th>Precision</th><th>Recall</th><th>Silhouette IoU</th><th>Voxel RGB error</th></tr>{''.join(rows)}</table>
<h2>Per-scene geometry at opacity 0.5</h2><table><tr><th>Scene</th><th>Voxel IoU</th><th>Image IoU</th></tr>{''.join(per_scene)}</table></main>'''
    (folder/'fresh-precision.html').write_text(page)


@torch.inference_mode()
def main(number):
    torch.set_num_threads(2)
    folder=DATA/str(number)
    record=json.loads((folder/'provenance.json').read_text())
    checkpoint=folder/record['checkpoint']
    assert pipeline.training.digest(checkpoint)==record['checkpoint_sha256']
    if isinstance(number, str):
        from daytime_image_teacher import build_model
        model = build_model(record['latent_dim'], variant=record['architecture']['variant'])
    else:
        model = import_module(f'{number:06}').build_model(record['latent_dim'])
    state=torch.load(checkpoint,weights_only=True,mmap=True,map_location='cpu')['state']
    model.load_state_dict(state,assign=True)
    model.eval()
    calibration_path=folder/'opacity-calibration.json'
    thresholds={'Field':.5,'Image':.5}
    if calibration_path.exists():
        calibration=json.loads(calibration_path.read_text())
        assert calibration['checkpoint_sha256']==record['checkpoint_sha256']
        thresholds={route:calibration['summary'][route]['threshold'] for route in thresholds}
    objects,audit=fresh_objects()
    rows=[]
    for obj in objects:
        target=pipeline.surface_field(obj,64,samples=640000,seed=731565)[None]
        source,_=pipeline.target_images(obj,64,(pipeline.ISO,))
        _,masks=pipeline.target_images(obj,64,pipeline.NOVEL)
        bg=source.new_tensor(pipeline.BACKGROUND)
        pixels=pipeline.quantize(source)
        source=torch.where((pixels==pipeline.quantize(bg)).all(-1,keepdim=True),bg,pixels.float()/255)
        predictions={'Field':model.decode(model.encode(target)),'Image':model.decode(model.image_code(source))}
        row=dict(name=obj['spec']['name'])
        for route,value in predictions.items():
            row[route]=dict(baseline=metrics(value,target,masks,.5),calibrated=metrics(value,target,masks,thresholds[route]))
        rows.append(row)
        print(row['name'],{route:row[route]['baseline']['iou'] for route in predictions},flush=True)
    summary={route:{setting:{metric:mean(row[route][setting][metric] for row in rows)
                            for metric in rows[0][route][setting]} for setting in ('baseline','calibrated')}
             for route in thresholds}
    output=dict(experiment=number,checkpoint_sha256=record['checkpoint_sha256'],audit=audit,
                thresholds=thresholds,summary=summary,scenes=rows)
    (folder/'fresh-precision.json').write_text(json.dumps(output,indent=2))
    write_report(number,output)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number',type=int)
    parser.add_argument('--html-only',action='store_true')
    args=parser.parse_args()
    if args.html_only:
        write_report(args.number,json.loads((DATA/str(args.number)/'fresh-precision.json').read_text()))
    else:
        main(args.number)
