"""Measure reconstruction of the established paired spatial detail probes on CPU."""
import argparse
from importlib import import_module
import json
from statistics import mean

import torch

import trace_detail as trace

DATA=trace.DATA
pipeline=trace.pipeline


def examples():
    corpus,_,_,_=pipeline.scenes.data.expanded_corpus()
    return [(name,pipeline.surface_field(obj,trace.SIDE,samples=640000,seed=731565))
            for group,name,obj in pipeline.cohorts(pipeline.training.ROOT,corpus.base) if group=='unseen']


@torch.inference_mode()
def evaluate(number, fields):
    folder=DATA/str(number)
    record=json.loads((folder/'provenance.json').read_text())
    checkpoint=folder/record['checkpoint']
    assert pipeline.training.digest(checkpoint)==record['checkpoint_sha256']
    if isinstance(number, str):
        from daytime_image_teacher import build_model
        model = build_model(record['latent_dim'], variant=record['architecture']['variant'])
    else:
        model=import_module(f'{number:06}').build_model(record['latent_dim'])
    state=torch.load(checkpoint,weights_only=True,mmap=True,map_location='cpu')['state']
    model.load_state_dict(state,assign=True)
    model.eval()
    result={route:{signal:{} for signal in trace.SIGNALS} for route in trace.ROUTES}
    for signal in trace.SIGNALS:
        for period in trace.PERIODS:
            gains={route:[] for route in trace.ROUTES}
            for axis in range(3):
                for name,target in fields:
                    pair=trace.paired_fields(target,signal,period,axis)
                    if pair is None:
                        continue
                    image=pipeline.render_field(pair,*pipeline.ISO,side=64)
                    outputs={'Field':model.decode(model.encode(pair)), 'Image':model.decode(model.image_code(image))}
                    for route,output in outputs.items():
                        gains[route].append(dict(name=name,axis=axis,gain=trace.output_gain(output,pair,signal)))
            for route,values in gains.items():
                result[route][signal][str(period)]=dict(gain=mean(row['gain'] for row in values),trials=len(values),scenes=values)
            print(number,signal,period,{route:result[route][signal][str(period)]['gain'] for route in trace.ROUTES},flush=True)
    data=dict(experiment=number,checkpoint_sha256=record['checkpoint_sha256'],periods=trace.PERIODS,
              objects=[name for name,_ in fields],results=result)
    (folder/'spatial-output-probe.json').write_text(json.dumps(data,indent=2))


def main(numbers):
    torch.set_num_threads(2)
    fields=examples()
    assert len(fields)==8
    for number in numbers:
        evaluate(number,fields)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('numbers',type=int,nargs='+')
    main(parser.parse_args().numbers)
