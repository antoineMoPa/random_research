"""Compare decoder sensitivity to structured image-code errors and matched random errors."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA=Path(__file__).resolve().parent/'data'
OUT=DATA/'precision-cycle'
MIXES=(0,.25,.5,.75,1)


def main(numbers):
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained',sharey=True)
    rows=[]
    for number in numbers:
        data=json.loads((DATA/str(number)/'latent-noise-probe.json').read_text())['held_out_summary']
        variants=data['variants']
        structured=[variants['field']['iou'],*[variants[f'image-mix-{mix}']['iou'] for mix in MIXES[1:-1]],variants['image']['iou']]
        random=[variants['field']['iou'],*[variants[f'matched-random-{mix}']['iou'] for mix in MIXES[1:-1]],variants['matched-random']['iou']]
        for axis,scores in zip(axes,(structured,random),strict=True):
            axis.plot(MIXES,scores,marker='o',label=str(number))
        rows.append(f'<tr><th>{number}</th><td>{data["field_rms"]:.3f}</td><td>{data["error_rms"]:.3f}</td>'+''.join(f'<td>{value:.2%}</td>' for value in (*structured,random[-1]))+'</tr>')
    for axis,title in zip(axes,('Structured image-code error','Matched RMS random error'),strict=True):
        axis.set_title(title)
        axis.set_xlabel('Error fraction')
        axis.set_ylabel('Held-out voxel IoU')
        axis.set_xticks(MIXES)
        axis.grid(alpha=.25)
        axis.legend(title='Experiment')
    fig.savefig(OUT/'latent-noise-comparison.webp',dpi=150,format='webp')
    plt.close(fig)
    page=f'''<!doctype html><meta charset="utf-8"><title>Latent error sensitivity</title><style>body{{background:#f1f1f1}}main{{max-width:1050px;margin:auto}}img{{width:100%;max-width:1050px}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:.45rem;border-bottom:1px solid #ccc}}</style>
<main><h1>Latent error sensitivity</h1><p><a href="research-summary.html">Supplementary research evidence</a></p><p>All 24 canonical held-out scenes. The structured error interpolates the voxel code toward the actual encoded RGB image. The isotropic control adds random perturbations with the same per-scene RMS norm. Decode all codes with the original frozen model and measure occupied-cell IoU at 0.5.</p>
<img src="latent-noise-comparison.webp" alt="Voxel IoU versus fraction of actual image-code error and matched random error"><table><tr><th>Experiment</th><th>Field code RMS</th><th>Image error RMS</th><th>Field IoU</th><th>25% image error</th><th>50% image error</th><th>75% image error</th><th>Image IoU</th><th>Full random error</th></tr>{''.join(rows)}</table></main>'''
    (OUT/'latent-noise-comparison.html').write_text(page)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('numbers',type=int,nargs='+')
    main(parser.parse_args().numbers)
