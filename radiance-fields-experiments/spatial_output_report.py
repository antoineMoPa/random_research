"""Compare spatial detail gain with the accepted reference using the established probes."""
import argparse
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA=Path(__file__).resolve().parent/'data'
OUT=DATA/'precision-cycle'
ROUTES=('Field','Image')
SIGNALS=('Color','Opacity')


def main(numbers):
    old=json.loads((DATA/'daytime/detail-trace.json').read_text())
    periods=old['periods']
    data={'154':old['experiments']['154']}
    for number in numbers:
        probe=json.loads((DATA/str(number)/'spatial-output-probe.json').read_text())
        assert probe['periods']==periods and probe['objects']==old['objects']
        data[str(number)]=probe['results']
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout='constrained',sharex=True)
    rows=[]
    for i,route in enumerate(ROUTES):
        for j,signal in enumerate(SIGNALS):
            axis=axes[i,j]
            for number,values in data.items():
                gains=[values[route][signal][str(period)]['gain'] for period in periods]
                axis.plot(periods,gains,marker='o',label=number)
                rows.append(f'<tr><th>{escape(route)} · {escape(signal)} · {number}</th>'+''.join(f'<td>{gain:.2%}</td>' for gain in gains)+'</tr>')
            axis.set_xscale('log',base=2)
            axis.set_xticks(periods,labels=[str(period) for period in periods])
            axis.set_title(f'{route} · {signal}')
            axis.set_ylabel('Recovered amplitude')
            axis.grid(alpha=.25)
            axis.legend(title='Experiment')
    for axis in axes[-1]:axis.set_xlabel('Stripe period (voxels)')
    fig.savefig(OUT/'spatial-output-comparison.webp',dpi=150,format='webp')
    plt.close(fig)
    heading=''.join(f'<th>{period}</th>' for period in periods)
    page=f'''<!doctype html><meta charset="utf-8"><title>Spatial output precision</title><style>body{{background:#f1f1f1}}main{{max-width:1000px;margin:auto}}img{{width:100%;max-width:900px}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:.45rem;border-bottom:1px solid #ccc}}</style>
<main><h1>Spatial detail transmission</h1><p><a href="index.html">Canonical research report</a> · <a href="../daytime/detail-trace.html">Previous layer trace</a></p>
<p>Amplitude recovered from paired, mass-balanced spatial perturbations of the eight held-out objects, along all three axes. Each value is a signed projection onto the input detail. The 154 reference comes from the prior FP32 GPU trace. New results use the same probes on FP32 CPU checkpoints.</p>
<img src="spatial-output-comparison.webp" alt="Recovered color and opacity amplitude versus stripe period for voxel and image routes"><table><tr><th>Route · signal · model</th>{heading}</tr>{''.join(rows)}</table></main>'''
    (OUT/'spatial-output-comparison.html').write_text(page)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('numbers',type=int,nargs='+')
    main(parser.parse_args().numbers)
