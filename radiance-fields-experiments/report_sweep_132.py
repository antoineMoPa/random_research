"""Summarize the completed learning-rate sweep from its saved evaluation results."""
from html import escape
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA = Path(__file__).resolve().parent / 'data'
OUT = DATA / 'sweep-132'


def read(path):
    return json.loads(path.read_text())


def main():
    trials = [(p.parent.name, read(p)) for p in sorted(OUT.glob('*/result.json'))]
    assert len(trials) == 14
    rates = [r['rate'] for _, r in trials]
    best_id, best = max(trials, key=lambda pair: pair[1]['field_iou'])
    best_image_id, best_image = max(trials, key=lambda pair: pair[1]['image_iou'])
    baseline = min(trials, key=lambda pair: abs(pair[1]['rate'] - .0011))
    full = read(DATA / '131/voxel-scores.json')
    full_scores = {route: mean(e[route]['voxel_iou'] for group in full.values() for e in group.values())
                   for route in ('Field', 'Image')}
    for _, trial in trials:
        assert trial['samples'] == best['samples']
        assert all(trial['scores'][g].keys() == full[g].keys() for g in full)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), constrained_layout=True)
    for ax, (title, values, ylabel) in zip(axes.flat, [
        ('Voxel and image reconstruction', [[100*r[f'{route}_iou'] for _, r in trials] for route in ('field','image')], 'Voxel IoU (%)'),
        ('Rendered color contrast', [[100*r['color'][route][0] for _, r in trials] for route in ('Field','Image')], 'Relative chroma (%)'),
        ('Rendered RGB error', [[100*r['color'][route][1] for _, r in trials] for route in ('Field','Image')], 'Mean absolute RGB error (%)'),
        ('Novel-view silhouette reconstruction', [[100*mean(e[route]['silhouette_iou'] for group in r['scores'].values() for e in group.values()) for _, r in trials] for route in ('Field','Image')], 'Silhouette IoU (%)'),
    ]):
        for line, label, color in zip(values, ('Voxel input','Image input'), ('#176d91','#b96a23')):
            ax.plot(rates, line, 'o-', color=color, label=label, markersize=4)
        ax.axvline(.0011, color='gray', linestyle=':', label='131 voxel LR')
        ax.axvline(best['rate'], color='#408045', linestyle='--', label='Best voxel IoU')
        ax.set(xscale='log', title=title, xlabel='Starting voxel learning rate', ylabel=ylabel)
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.savefig(OUT / 'learning-rate-curves.webp', dpi=150, facecolor='#f1f1f1', pil_kwargs={'lossless': True, 'exact': True})
    plt.close(fig)

    rows = []
    for number, r in trials:
        metrics = [r['field_iou'], r['image_iou'], *r['color']['Field'], *r['color']['Image']]
        wins = sum(r['scores'][group][name]['Field']['voxel_iou'] > value['Field']['voxel_iou']
                   for group, entries in baseline[1]['scores'].items() for name, value in entries.items())
        rows.append(f'<tr class="{"winner" if number==best_id else ""}"><th><a href="{number}/index.html">{number}</a></th>'
                    f'<td>{r["rate"]:.5g}</td><td>{r["image_lr"]:.5g}</td>'+
                    ''.join(f'<td>{v:.2%}</td>' for v in metrics)+f'<td>{wins}/24</td></tr>')
    # Compare a low-rate contender, the rate nearest 131, the winner and the highest rate.
    chosen = ['06', baseline[0], best_id, '13', '14']
    chosen = list(dict.fromkeys(chosen))
    trial_by_id = dict(trials)
    galleries = []
    for i in (0, 1, 3, 6, 7, 14, 22):
        sample = best['samples'][i]
        galleries.append(f'<h3>{escape(sample["name"])}</h3><div class="scroll"><table class="examples"><tr><th>Model / voxel LR</th><th>RGB input</th><th>Voxel target</th><th>Image → voxel</th><th>Voxel → voxel</th></tr>')
        for number, directory, label in [('131','../131','Full 131 · 0.0011')]+[
            (n,n,f'{n} · {trial_by_id[n]["rate"]:.5g}') for n in chosen]:
            galleries.append(f'<tr><th>{escape(label)}</th>'+''.join(
                f'<td><img loading="lazy" src="{directory}/{name}.webp" alt="{escape(label)} {name}"></td>'
                for name in (f'input-{i}', f'Target-{i}-0', f'Image-{i}-0',f'Field-{i}-0'))+'</tr>')
        galleries.append('</table></div>')
    ranked = sorted(trials, key=lambda t: -t[1]['field_iou'])
    low = trial_by_id['06']
    trace = read(DATA/'131/detail-trace.json')['experiments']['131']
    gain = trace['Field']['Color']['32']['gain']
    full_chroma = '70.4%'
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>132 · Learning-rate sweep findings</title>
<style>body{{background:#f1f1f1;color:#222}}main{{max-width:1024px;margin:auto;padding:0 12px}}table{{border-collapse:collapse;width:100%}}td,th{{padding:6px;text-align:left;border-bottom:1px solid #ccc}}.winner{{background:#dcebd9}}img{{width:100%;height:auto;display:block}}.scroll{{overflow:auto}}.examples{{table-layout:fixed;min-width:760px}}.numbers{{min-width:850px}}p,li{{line-height:1.5}}</style>
<main><h1>132 · Learning-rate sweep findings</h1>
<p><a href="../index.html">Experiments</a> · <a href="index.html">Sweep status</a> · <a href="../../sweep_132.py">Training script</a> · <a href="../131/index.html">Full-size experiment 131</a> · <a href="../seen-comparison/index.html">Seen-object comparison</a></p>
<p>All 14 trials completed. Each used 50,378,368 parameters, a 2,048-value latent, 21,901 training entries, 6,000 voxel steps and 4,000 image steps. Starting rates span 3,000×. Image learning rates are 70% of voxel learning rates; both decay according to the original cosine schedules. Scores average 24 unseen scenes.</p>
<h2>Findings</h2>
<ul>
<li><strong>Best geometry: {best['rate']:.6g}.</strong> Trial {best_id} scored {best['field_iou']:.2%} voxel IoU and {best['image_iou']:.2%} image IoU. Its voxel LR is {best['rate']/.0011:.2f}× the full-size 131 rate.</li>
<li>Trial 06 at {low['rate']:.6g} also performed well ({low['field_iou']:.2%}). The difference from the winner is only {(best['field_iou']-low['field_iou'])*100:.2f} percentage points. Several rates between 0.00012 and 0.00473 fall within two points of the winner.</li>
<li>The best image IoU was {best_image['image_iou']:.2%} at trial {best_image_id} ({best_image['rate']:.6g}). Trial {best_id} is within {(best_image['image_iou']-best['image_iou'])*100:.2f} points of that result.</li>
<li>Trial 13 (LR 0.0162) collapsed to 0% geometry IoU in both routes. Trial 14 (LR 0.03) recovered to 34.70% voxel IoU. This single-seed sweep shows an unstable high-rate region.</li>
<li>The smaller models still reproduce weak color contrast. The geometry winner has {best['color']['Field'][0]:.1%} voxel chroma and {best['color']['Field'][1]:.1%} visible RGB error. Full 131 has {full_chroma} voxel chroma and {full_scores['Field']:.2%} voxel IoU. The reduced model and abbreviated schedule also affect this gap.</li>
</ul>
<h2>Learning-rate curves</h2><img src="learning-rate-curves.webp" alt="Log-scale learning rate versus geometry and color metrics">
<h2>All 14 results</h2>
<p>Chroma is the relative RGB channel spread on overlapping colorful foreground pixels; 100% is ideal. RGB error is measured on those same pixels. Field wins compare each unseen scene with trial {baseline[0]}, the sampled learning rate nearest 131. Click a trial for all 24 reconstructions.</p>
<div class="scroll"><table class="numbers"><tr><th>Trial</th><th>Voxel LR</th><th>Image LR</th><th>Voxel IoU</th><th>Image IoU</th><th>Voxel chroma</th><th>Voxel RGB error</th><th>Image chroma</th><th>Image RGB error</th><th>Field wins</th></tr>{''.join(rows)}</table></div>
<h2>Full-size 131 context</h2><p>131 achieved {full_scores['Field']:.2%} voxel IoU and {full_scores['Image']:.2%} image IoU. Its 32-voxel color pattern recovery increased to {gain:.2%}, from 7.12% in 130 and 3.04% in 128. The fine four-voxel pattern remains below 0.4% recovery. <a href="../131/detail-trace.html">Layer detail diagnostic</a>.</p>
<h2>Matched isometric reconstructions</h2><p>Seven representative unseen scenes, comparing full-size 131, a lower-rate contender, the closest reference rate, the geometry winner, the collapsed trial and the highest LR.</p>
{''.join(galleries)}
<h2>Suggested follow-up</h2>
<p>Try the full-size architecture at 0.00473 and 0.00255, keeping the existing training length and dataset. The smaller sweep suggests these rates are worth testing, but scaling the widths and latent back up can shift the optimum. Repeat promising settings with multiple seeds and a fresh held-out cohort before selecting a final model. The winner's 193 MB checkpoint is retained locally.</p>
</main></html>'''
    (OUT / 'report.html').write_text(page)


if __name__ == '__main__':
    main()
