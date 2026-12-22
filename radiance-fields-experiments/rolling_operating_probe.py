"""Select precision-oriented thresholds on seen scenes, then evaluate held-out and fresh geometry."""
import torch

from daytime_fresh import fresh_objects
from daytime_image_teacher import build_model
from image_translation_ensemble import ensemble_field, summary as ensemble_summary
from opacity_calibration import pipeline, summarize, scores
from rolling_experiment import BASELINE, append, helpers

FLOORS = (.95, .90, .80)


def choose(settings, seen, held_out, threshold_at):
    baseline = (0, threshold_at.index(.5))
    floor_recall = seen(*baseline)['recall']
    selected = []
    for floor in FLOORS:
        eligible = [setting for setting in settings if seen(*setting)['recall'] >= floor * floor_recall]
        radius, index = max(eligible, key=lambda setting: (seen(*setting)['precision'], seen(*setting)['iou']))
        selected.append(dict(recall_floor=floor, radius=radius, threshold=threshold_at[index],
                             seen=seen(radius,index), held_out=held_out(radius,index)))
    return [dict(recall_floor=1.0,radius=0,threshold=.5,seen=seen(*baseline),held_out=held_out(*baseline)), *selected]


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    record = helpers.read(BASELINE/'provenance.json')
    checkpoint = BASELINE/record['checkpoint']
    assert pipeline.training.digest(checkpoint)==record['checkpoint_sha256']
    calibration = helpers.read(BASELINE/'opacity-calibration.json')
    ensemble = helpers.read(BASELINE/'image-translation-ensemble.json')
    assert calibration['checkpoint_sha256']==ensemble['checkpoint_sha256']==record['checkpoint_sha256']
    thresholds = calibration['thresholds']
    assert thresholds==ensemble['thresholds']
    field_settings = [(0,i) for i in range(len(thresholds))]
    image_settings = [(radius,i) for radius in (0,*ensemble['radii']) for i in range(len(thresholds))]
    field = choose(field_settings,lambda r,i:summarize(calibration['seen'],'Field',i),
                   lambda r,i:summarize(calibration['held_out'],'Field',i),thresholds)
    image = choose(image_settings,lambda r,i:ensemble_summary(ensemble['seen'],r,i),
                   lambda r,i:ensemble_summary(ensemble['held_out'],r,i),thresholds)
    # Evaluate the exact seen-selected thresholds on the independent source-audited cohort.
    model = build_model(record['latent_dim'],variant=record['architecture']['variant'])
    model.load_state_dict(torch.load(checkpoint,weights_only=True,mmap=True,map_location='cpu')['state'],assign=True)
    model.eval()
    objects,audit=fresh_objects()
    assert audit==helpers.read(BASELINE/'fresh-precision.json')['audit']
    rows=[]
    for obj in objects:
        target=pipeline.surface_field(obj,64,samples=640000,seed=731565)[None]
        source,_=pipeline.target_images(obj,64,(pipeline.ISO,))
        bg=source.new_tensor(pipeline.BACKGROUND);pixels=pipeline.quantize(source)
        source=torch.where((pixels==pipeline.quantize(bg)).all(-1,keepdim=True),bg,pixels.float()/255)
        initial=model.decode(model.image_code(source))
        field_prediction=model.decode(model.encode(target))
        variants={str(radius):scores(ensemble_field(model,source,radius,initial)[...,3],target[...,3])
                  for radius in {point['radius'] for point in image}}
        rows.append(dict(name=obj['spec']['name'],Field=scores(field_prediction[...,3],target[...,3]),variants=variants))
    for point in field:
        point['fresh']=summarize(rows,'Field',thresholds.index(point['threshold']))
    for point in image:
        point['fresh']=ensemble_summary(rows,point['radius'],thresholds.index(point['threshold']))
    append(dict(event='diagnostic',description='Seen-selected precision operating points with retained recall',checkpoint_sha256=record['checkpoint_sha256'],audit=audit, Field=field,Image=image))
    for route,points in (('Field',field),('Image',image)):
        print(route,points,flush=True)


if __name__=='__main__':
    main()
