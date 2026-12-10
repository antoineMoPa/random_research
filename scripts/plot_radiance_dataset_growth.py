"""Plot fixed known/unseen reconstruction checks across dataset growth."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'radiance-fields-experiments/data'
TASK = ROOT / '.moontasks/for-next-expriment-in-neural-radience-fdd60041-caf3-4b81-87c7-763776a2608c'


def read(path):
    return json.loads(path.read_text())


def main():
    rows = []
    for number in [82, *range(84, 1000)]:
        folder = DATA / str(number)
        paths = [folder / name for name in ('provenance.json', 'quality-gate.json',
            'varied-angles-image-to-3d-scores.json', 'model-orbit-image-to-3d-scores.json')]
        if not all(path.is_file() for path in paths):
            continue
        record, gate, clean, orbit = map(read, paths)
        model = str(number)
        row = dict(number=number, count=record['object_count'], passed=gate['passed'],
                   prompt=gate['prompts']['canonical']['mean_rmse'],
                   prompt_limit=gate['prompts']['canonical']['mean_limit'])
        for cohort in ('seen', 'unseen'):
            clean_values = clean['summary'][cohort][model]['canonical']
            orbit_values = orbit['summary'][cohort][model]
            for metric in ('novel_silhouette_iou', 'novel_rgb_rmse'):
                row[f'clean_{cohort}_{metric}'] = clean_values[metric]
                row[f'orbit_{cohort}_{metric}'] = (orbit_values['reference_orbit'][metric]
                    + 2 * orbit_values['other_orbit_angles'][metric]) / 3
        rows.append(row)
    if not rows:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    for axis, source, metric, title in zip(axes.flat,
            ('clean', 'orbit', 'clean', 'orbit'),
            ('novel_silhouette_iou', 'novel_silhouette_iou', 'novel_rgb_rmse', 'novel_rgb_rmse'),
            ('Clean image · silhouette overlap ↑', 'Recycled image · silhouette overlap ↑',
             'Clean image · RGB error ↓', 'Recycled image · RGB error ↓')):
        for cohort, label in (('seen', 'Known'), ('unseen', 'Unseen')):
            axis.plot([r['count'] for r in rows], [r[f'{source}_{cohort}_{metric}'] for r in rows],
                      marker='o', label=label)
            for r in rows:
                if not r['passed']:
                    axis.scatter(r['count'], r[f'{source}_{cohort}_{metric}'], marker='x', color='red')
        axis.set_title(title)
        axis.set_xlabel('Training entries')
        axis.grid(alpha=.25)
        axis.legend()
    fig.suptitle('Dataset growth · fixed held-out object comparisons')
    TASK.mkdir(parents=True, exist_ok=True)
    fig.savefig(TASK / 'dataset-growth-quality.png', dpi=160)
    plt.close(fig)
    (TASK / 'dataset-growth-quality.json').write_text(json.dumps(rows, indent=2) + '\n')
    attachments = TASK / 'file_attachments.txt'
    lines = attachments.read_text().splitlines() if attachments.exists() else []
    if 'dataset-growth-quality.png' not in lines:
        attachments.write_text('\n'.join([*lines, 'dataset-growth-quality.png']) + '\n')


if __name__ == '__main__':
    main()
