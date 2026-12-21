"""Compare spatial signal transmission among the strongest overnight candidates."""
import argparse
import base64
import json
from pathlib import Path

import torch
import trace_detail as trace

OUT = trace.DATA/'overnight'


def main(numbers, output=OUT, append=False):
    global OUT
    OUT=Path(output)
    OUT.mkdir(exist_ok=True)
    trace.OUT=OUT
    examples=trace.unseen_fields()
    data=dict(periods=trace.PERIODS,objects=[name for name,_ in examples],experiments={},sources={})
    if append and (OUT/'detail-trace.json').exists():
        existing=json.loads((OUT/'detail-trace.json').read_text())
        assert existing['objects']==data['objects'] and existing['periods']==list(trace.PERIODS)
        data=existing
    with torch.inference_mode():
        for number in numbers:
            if str(number) in data['experiments']:
                continue
            folder=trace.DATA/str(number)
            record=json.loads((folder/'provenance.json').read_text())
            data['sources'][str(number)]='FP32 training checkpoint' if (folder/record['checkpoint']).exists() else 'Retained mixed-FP16 browser weights'
            model=trace.load_model(number)
            data['experiments'][str(number)]=trace.evaluate(model,examples,number)
            del model
            torch.cuda.empty_cache()
            data['probe_images']={p.name:'data:image/webp;base64,'+base64.b64encode(p.read_bytes()).decode('ascii')
                                  for p in (OUT/'detail-trace').glob('*.webp')}
            (OUT/'detail-trace.json').write_text(json.dumps(data,separators=(',',':')))
            trace.write_report(data)
    # The source label is important for the retained quantized candidate.
    path=OUT/'detail-trace.html'
    html=path.read_text()
    sources='; '.join(f'{number}: {source}' for number,source in data['sources'].items())
    path.write_text(html.replace('<p id="finding"></p>',f'<p>{sources}.</p><p id="finding"></p>'))
    if OUT.name=='daytime':
        import daytime_seen
        available=[]
        for number in dict.fromkeys([143,144,149,150,*numbers]):
            folder=trace.DATA/str(number)
            if (folder/'provenance.json').exists() and ((folder/'runs/latent/training.pt').exists() or
                    (trace.DATA.parent/'model-viewer/published'/f'latent-{number}.json').exists()):
                available.append(number)
        daytime_seen.main(available)
        if 154 in numbers:
            import daytime_fresh
            daytime_fresh.main([125,143,152,153,154])
    index=OUT/'index.html'
    page=index.read_text()
    if 'detail-trace.html' not in page:
        index.write_text(page.replace('<h2>Matched reconstruction examples</h2>',
                                      '<p><a href="detail-trace.html">Spatial color and opacity bit-density trace</a></p><h2>Matched reconstruction examples</h2>',1))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('numbers',type=int,nargs='+')
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--append',action='store_true')
    args=parser.parse_args()
    main(args.numbers,args.output,args.append)
