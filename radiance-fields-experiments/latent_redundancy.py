"""Measure how distinct the increased latent channels became after widening."""
import argparse
import json
from pathlib import Path
from statistics import mean
import torch

from latent_growth import source_state, DATA

OUT=DATA/'daytime'


@torch.no_grad()
def measure(number):
    state,record=source_state(number)
    parent=record['parent_experiment']
    parent_record=json.loads((DATA/str(parent)/'provenance.json').read_text())
    old_dim,new_dim=parent_record['latent_dim'],record['latent_dim']
    groups=4
    if new_dim<=old_dim or new_dim%old_dim:
        raise ValueError('Expected a widened latent')
    factor=new_dim//old_dim
    width=old_dim//groups
    result=dict(experiment=number,parent=parent,old_dim=old_dim,new_dim=new_dim,
                mode=record.get('architecture',{}).get('growth_mode','replicate'),tensors={})
    for name,axis in [('field_encoder.0.weight',0),('image_encoder.1.weight',0),('planes.0.weight',1)]:
        matrix=state[name].movedim(axis,0)
        # Consistent stride sample keeps the diagnostic bounded for very large matrices.
        rows=matrix[:,::8].float().reshape(groups,factor,width,-1)
        cosines=[];relative=[]
        for replica in range(1,factor):
            base,other=rows[:,0],rows[:,replica]
            cosines.append(float(torch.nn.functional.cosine_similarity(base,other,dim=-1).mean()))
            relative.append(float((base-other).square().mean().sqrt()/base.square().mean().sqrt().clamp_min(1e-8)))
        result['tensors'][name]=dict(mean_replica_cosine=mean(cosines),relative_difference=mean(relative))
    return result


def main(numbers):
    OUT.mkdir(exist_ok=True)
    path=OUT/'latent-redundancy.json'
    results=json.loads(path.read_text()) if path.exists() else {}
    for number in numbers:
        result=measure(number);results[str(number)]=result
        print(json.dumps(result),flush=True)
    path.write_text(json.dumps(results,indent=2))
    rows=[]
    for number,result in results.items():
        for name,values in result['tensors'].items():
            rows.append(f'<tr><th>{number}</th><td>{result["mode"]}</td><td>{name}</td><td>{values["mean_replica_cosine"]:.6f}</td><td>{values["relative_difference"]:.2%}</td></tr>')
    (OUT/'latent-redundancy.html').write_text(f'''<!doctype html><meta charset="utf-8"><title>Latent redundancy</title>
<style>body{{background:#f1f1f1}}main{{max-width:1024px;margin:auto}}td,th{{padding:.4rem;text-align:left;border-bottom:1px solid #ccc}}table{{border-collapse:collapse}}</style>
<main><h1>Latent widening redundancy</h1><p><a href="index.html">Daytime report</a> · <a href="../../latent_redundancy.py">Diagnostic script</a></p>
<p>Compare each added latent row or decoder column with the corresponding original slot, on an evenly sampled set of matrix coefficients. A cosine close to one indicates highly similar weight vectors. This measures weight redundancy, not the exact information content of the latent.</p>
<table><tr><th>Experiment</th><th>Initialization</th><th>Layer</th><th>Cosine similarity</th><th>Relative difference</th></tr>{''.join(rows)}</table>
<p>Replicated channels in 146 remained almost identical after a full training schedule. An independent-channel widening instead preserves the original slots and initializes the new feature rows separately.</p></main>''')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('numbers',nargs='+',type=int)
    main(parser.parse_args().numbers)
